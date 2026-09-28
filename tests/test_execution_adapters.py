"""Optional integrations cannot grant trust to subclasses or change a live plan."""
import pytest
from pydyn.dynamics import _execution_adapters as adapters
from pydyn.dynamics._execution import trusted_hook, trusted_evaluator


def test_exact_immutable_adapter_registration(monkeypatch):
    monkeypatch.setattr(adapters, '_evaluators', {})
    monkeypatch.setattr(adapters, '_hooks', {})
    class Evaluator:
        pass
    class Hook:
        pass
    class Derived(Evaluator):
        pass
    class DerivedHook(Hook):
        pass
    trusted = lambda value: True
    before = adapters.signature()
    adapters.register(Evaluator, trusted=trusted, binding=adapters.PhysicalBinding,
                      hook_type=Hook, trusted_hook=trusted)
    assert adapters.signature() != before
    assert trusted_evaluator(Evaluator()) and trusted_hook(Hook())
    assert not trusted_evaluator(Derived()) and not trusted_hook(DerivedHook())
    with pytest.raises(ValueError, match='immutable'):
        adapters.register(Evaluator, trusted=lambda value: True,
                          binding=adapters.PhysicalBinding, hook_type=Hook, trusted_hook=trusted)


@pytest.mark.parametrize('method', ['compute', 'planned_requests', 'invalidate'])
@pytest.mark.parametrize('scope', ['instance', 'class'])
def test_evaluator_overrides_are_checked_boundaries(monkeypatch, method, scope):
    from pydyn.forces import ForceEvaluator, ForceRegistry
    evaluator = ForceEvaluator(ForceRegistry())
    assert trusted_evaluator(evaluator)
    original = getattr(ForceEvaluator, method)
    def customized(self, *args, **kwargs):
        return original(self, *args, **kwargs)
    if scope == 'class':
        monkeypatch.setattr(ForceEvaluator, method, customized)
    else:
        from types import MethodType
        monkeypatch.setattr(evaluator, method, MethodType(customized, evaluator))
    assert not trusted_evaluator(evaluator)
