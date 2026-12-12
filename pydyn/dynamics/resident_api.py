"""Registration API for optional adapters to PyDyn's resident device loop."""

__all__ = ['RESIDENT_API_VERSION', 'ResidentBinding', 'register_resident_provider']

RESIDENT_API_VERSION = 1  # Static pairs_v1 TorchScript binding contract.


class ResidentBinding:
    """One trajectory's physical evaluator and optional static pairs_v1 model.

    ``base`` is an ordinary ForceEvaluator for the physical model alone (NEP or
    an eligible OptimizedMiaoForceModel with the HotPP replay extension).
    ``hooks`` lists the exact simulation hook objects the binding replaces, in
    simulation order. All configuration probes leave the trajectory untouched.
    Empty model data selects physical-only execution. A bias binding supplies
    the original TorchScript artifact bytes, the runtime history tensor mapping,
    the CV dimension, and optionally the positive interval for log publication.
    """

    implementation = 'Physical NEP'
    artifact = b''
    history = None
    cv_size = 0
    log_interval = None

    def __init__(self, evaluator):
        self.base = evaluator
        self.hooks = []

    def unsupported(self, sim):
        """Return a fallback reason or None before resident state is allocated."""
        return None

    def neighbor_parameters(self, service):
        """Return the sampling cutoff and maximum active neighbors per atom."""
        return service.cutoff, 1

    def check_neighbor_service(self, service):
        """Return whether the bias uses the physical model's checked service."""
        return True

    def key(self):
        """Return an immutable snapshot of the bound resident configuration."""
        return None

    def model_signature(self):
        """Return a signature that changes with the complete serialized model."""
        return None

    def validate(self, execution):
        """Check live integration invariants at resident execution boundaries."""

    def record_calls(self, delta):
        """Account for the additional force/model evaluations made by PyDyn."""

    def publish(self, execution):
        """Publish through execution.committed_values() and committed_step."""

    def publish_boundary(self, execution):
        """Check geometry and call execution.refresh_at_current_step() if edited."""

    def write_logs(self):
        """Write the independently owned committed publication when due."""


def register_resident_provider(provider_type, *, matches, binding, key, hook_type, trusted_hook):
    """Register an immutable adapter for an exact provider class.

    ``matches(provider)`` accepts only supported instance layouts. The selected
    ``binding(evaluator, provider)`` factory returns a ``ResidentBinding`` for
    the sole provider of an ordinary ``ForceEvaluator`` and ``ForceRegistry``.
    ``key(provider)`` snapshots relevant identities and configuration in immutable,
    equality-safe values. ``trusted_hook(hook)`` checks original semantics of
    an exact ``hook_type`` for resident execution. All probes are pure.

    Multiple registrations may share a provider class, for example when matching
    different compositions. A public adapter applies only for a unique match
    outside embedded adapter ownership. A registration does not change normal
    Python force or hook execution. Repeating the same callback objects is
    idempotent. Register package-level callbacks before preparing a simulation
    that uses them.
    """
    from ._execution_adapters import register_public_provider

    register_public_provider(provider_type, matches=matches, binding=binding, key=key,
                             hook_type=hook_type, trusted_hook=trusted_hook)
