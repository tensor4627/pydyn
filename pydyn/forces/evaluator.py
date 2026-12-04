"""Force property routing and evaluation helpers.
力属性路由和评估辅助工具。
"""

from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

from ..protocols import ForceProviderLike
from .base import ForceModel
from .cache import fields_intersect, normalize_fields


class ForceRegistry:
    """Map requested force properties to provider models.
    将请求的力属性映射到提供这些属性的模型。

    A registry allows one dynamics ensemble to use different providers for
    different quantities, for example atomic forces from an ML potential and
    spin torques from a spin Hamiltonian.
    / registry 允许一个动力学系综为不同物理量使用不同模型，例如原子力来自
    ML 势，自旋力矩来自自旋哈密顿量。
    """

    def __init__(
        self,
        mapping: Optional[Dict[str, ForceProviderLike]] = None,
        default_model: Optional[ForceProviderLike] = None,
    ) -> None:
        self._providers: Dict[str, Any] = {}
        self.default_model = default_model
        if mapping:
            for prop, model in mapping.items():
                self.register(prop, model)

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceRegistry":
        """Create a registry that routes all properties to one model."""
        return cls(default_model=model)

    def register(self, properties, model: ForceProviderLike) -> None:
        """Register one model for one property or an iterable of properties."""
        if isinstance(properties, str):
            properties = [properties]
        for prop in properties:
            self._providers[prop] = model

    def model_for(self, prop: str) -> ForceProviderLike:
        """Return the model responsible for a property."""
        if prop in self._providers:
            return self._providers[prop]
        if self.default_model is not None:
            return self.default_model
        known = sorted(self._providers)
        raise KeyError(
            f"No force provider registered for property '{prop}'. "
            f"Registered properties: {known}"
        )

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that requested properties can be routed to providers."""
        missing = []
        for prop in properties:
            model = self.model_for(prop)
            if prop in self._providers:
                continue
            implemented = self._declared_properties(model)
            if implemented is not None and prop not in implemented:
                missing.append((prop, model, implemented))
        if missing:
            parts = []
            for prop, model, implemented in missing:
                model_name = model.__class__.__name__
                parts.append(
                    f"'{prop}' from {model_name} "
                    f"(implemented_properties={sorted(implemented)})"
                )
            raise ValueError(
                "Force provider cannot provide required properties: "
                + "; ".join(parts)
            )

    @staticmethod
    def _declared_properties(model: ForceProviderLike) -> Optional[set]:
        """Read instance/MRO declarations, ignoring ForceModel's placeholder."""
        if "implemented_properties" not in getattr(model, "__dict__", {}):
            for cls in type(model).__mro__:
                if "implemented_properties" in cls.__dict__:
                    if cls is ForceModel:
                        return None
                    break
            else:
                return None
        implemented = getattr(model, "implemented_properties", None)
        if implemented is None:
            return None
        return set(implemented)

    def group_by_model(
        self, properties: Iterable[str]
    ) -> "OrderedDict[ForceProviderLike, List[str]]":
        """Group requested properties by provider while preserving order."""
        grouped: "OrderedDict[ForceProviderLike, List[str]]" = OrderedDict()
        for prop in properties:
            model = self.model_for(prop)
            grouped.setdefault(model, []).append(prop)
        return grouped


class ForceEvaluator:
    """Evaluate requested properties through a ForceRegistry.
    通过 ForceRegistry 评估请求的属性。
    """

    def __init__(self, registry: ForceRegistry) -> None:
        self.registry = registry
        self._request_scope = None
        self.results: Dict[str, Any] = {}

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceEvaluator":
        """Create an evaluator that routes all properties to one model."""
        return cls(ForceRegistry.from_model(model))

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that this evaluator can provide all requested properties."""
        self.registry.validate_properties(properties)

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute requested properties and return a merged result dict."""
        return self._compute(state, context, properties, fresh=False)

    def compute_fresh(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate after a caller-controlled geometry update.

        Providers may expose ``compute_fresh`` to bypass their general
        state-cache comparison.  This is only safe when the caller owns the
        state transition and has already established the provider's static
        contract.  Providers without that optional capability must expose reliable
        ``invalidate_results`` before their ordinary ``compute`` can be used.
        """
        return self._compute(state, context, properties, fresh=True)

    def _compute(self, state, context, properties, *, fresh):
        """Share routing and result validation for cached and fresh calls."""
        method_name = "compute_fresh" if fresh else "compute"
        if properties is None:
            if self.registry.default_model is None:
                raise ValueError(
                    f"ForceEvaluator.{method_name}(properties=None) requires a "
                    "default force model"
                )
            model = self.registry.default_model
            self._evaluate_model(model, state, context, None, fresh)
            self.results = dict(model.results)
            return self.results

        self.validate_properties(properties)
        grouped = self.registry.group_by_model(properties)
        results: Dict[str, Any] = {}
        for model, props in grouped.items():
            requested = props
            if self._request_scope is not None and self._request_scope[0] is state:
                planned = self._request_scope[1].get(model, ())
                requested = list(dict.fromkeys((*props, *planned)))
            self._evaluate_model(model, state, context, requested, fresh)
            for prop in props:
                results[prop] = model.results[prop]
        self.results = results
        return self.results

    @contextmanager
    def planned_requests(self, state, requests_by_provider):
        """Expand reads only within one declared op and for this exact State."""
        previous = self._request_scope
        self._request_scope = (state, requests_by_provider)
        try:
            yield
        finally:
            self._request_scope = previous

    def _evaluate_model(self, model, state, context, props, fresh):
        try:
            self._compute_method(model, fresh)(state, context, properties=props)
            if props is not None:
                self._validate_results(model, props)
        except BaseException:
            self.results.clear()
            invalidate = getattr(model, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
            else:
                model.results.clear()
            raise

    @staticmethod
    def _compute_method(model, fresh):
        if not fresh:
            return model.compute
        method = getattr(model, "compute_fresh", None)
        if callable(method):
            return method
        invalidate = getattr(model, "invalidate_results", None)
        if not callable(invalidate):
            raise TypeError("Fresh evaluation requires compute_fresh or invalidate_results")
        invalidate()
        return model.compute

    def providers(self):
        """Unique providers, including the default, in stable order."""
        seen = set()
        for model in (self.registry.default_model, *self.registry._providers.values()):
            if model is not None and id(model) not in seen:
                seen.add(id(model))
                yield model

    def invalidate(self, fields=None, *, state=None, context=None):
        """Discard affected physical results without rebuilding neighbor graphs."""
        fields = normalize_fields(fields)
        if fields == frozenset():
            return
        self.results.clear()
        for model in self.providers():
            # Full invalidation also covers parameters outside declared State inputs.
            if fields is not None and not fields_intersect(
                fields, getattr(model, "cache_state_fields", None)
            ):
                continue
            # A committed MC trial may already have results for the final state.
            matches = getattr(model, "cache_matches", None)
            if fields is not None and state is not None and callable(matches) and matches(state, context):
                continue
            invalidate = getattr(model, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
            else:
                model.results.clear()
                if hasattr(model, "state"):
                    model.state = None

    def begin_batch(self) -> None:
        """Notify unique providers that a multi-step evaluation batch starts."""
        self._notify_batch("begin_batch")

    def end_batch(self) -> None:
        """Flush deferred provider checks at a multi-step batch boundary."""
        self._notify_batch("end_batch")

    def _notify_batch(self, method_name):
        seen = set()
        models = [self.registry.default_model, *self.registry._providers.values()]
        for model in models:
            if model is None or id(model) in seen:
                continue
            seen.add(id(model))
            callback = getattr(model, method_name, None)
            if callback is not None:
                callback()

    @staticmethod
    def _validate_results(model: ForceProviderLike, properties: Iterable[str]) -> None:
        """Validate that a provider returned all explicitly requested results."""
        missing = [prop for prop in properties if prop not in model.results]
        if missing:
            model_name = model.__class__.__name__
            available = sorted(model.results)
            raise ValueError(
                f"{model_name} missing requested results: {missing}. "
                f"Available results: {available}"
            )


# Preserve original evaluator behavior when optional execution bypasses Python.
_EXECUTION_ORIGINALS = {name: getattr(ForceEvaluator, name) for name in
    ('compute', 'compute_fresh', '_compute', 'planned_requests', 'invalidate',
     'validate_properties', 'begin_batch', 'end_batch', '_evaluate_model',
     '_compute_method', '_validate_results', 'providers', '_notify_batch')}

_RESIDENT_REGISTRY_ORIGINALS = {name: getattr(ForceRegistry, name) for name in
    ('model_for', 'group_by_model', 'validate_properties', '_declared_properties')}
