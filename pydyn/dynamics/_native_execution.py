"""Optional native affine NPT fragments; all public/callback boundaries stay live."""
from types import SimpleNamespace
import cupy as cp
from ..constants import Constants
from ..forces.properties import FORCES


def load_native():
    try:
        from . import _native_npt
    except ImportError as error:
        # A missing optional extension is a fallback; an installed but broken
        # binary is an actionable build error, not a silent performance change.
        import importlib.util
        if importlib.util.find_spec(__package__+'._native_npt') is not None:
            raise
        return None
    return _native_npt


def prepare_native(sim, config):
    module=load_native()
    if module is None or sim.state.N > (2**31-1)//3:
        return None
    axes=[config.components.index(a) if a in config.components else -1 for a in ('x','y','z')]
    executor=module.Executor(sim.state.N,axes,sim.dt,Constants.e_to_mv2)
    # Warm the kernels/allocator only on unrelated arrays, without force calls.
    dummy=SimpleNamespace(N=2,r=cp.zeros((2,3)),p=cp.zeros((2,3)),m=cp.ones(2),box=cp.eye(3))
    chain=SimpleNamespace(box_p=cp.zeros(len(config.components)),W=cp.ones(len(config.components)))
    warm=module.Executor(2,axes,sim.dt,Constants.e_to_mv2)
    forces=cp.zeros((2,3))
    warm.flow(dummy,chain,forces);warm.box(dummy,chain);warm.momentum(dummy,chain,forces)
    cp.cuda.get_current_stream().synchronize()
    return executor


def remaining_nodes(sim, executor):
    box_op=sim.ensemble.op_list[5][0]
    momentum=sim.ensemble.op_list[6][0]
    def box(state,context,dt):
        chain=state.get_extension('mttk_barostat',required=True)
        result=executor.box(state,chain)
        if result is None:
            retain_storage(state, ('box',), lambda: box_op.apply(state,context,dt)) if isinstance(executor, ResidentAffine) else box_op.apply(state,context,dt)
        else:
            state.box=result
    def second_momentum(state,context,dt):
        chain=state.get_extension('mttk_barostat',required=True)
        forces=momentum.force_evaluator.compute(state,context,properties=[FORCES])[FORCES]
        result=executor.momentum(state,chain,forces)
        if result is None:
            apply = lambda: momentum._apply_forces(state,context,dt,forces)
            retain_storage(state, ('p',), apply) if isinstance(executor, ResidentAffine) else apply()
        else:
            state.p=result
    from ._native_chains import compile_nodes
    return {5:box,6:second_momentum,**compile_nodes(sim,load_native())}


def retain_storage(state, names, apply):
    """Publish reference outputs into resident buffers before the next node."""
    owned = {name: getattr(state, name) for name in names}
    try:
        apply()
    finally:
        for name, original in owned.items():
            result = getattr(state, name)
            if result is not original:
                if (type(result) is not cp.ndarray or result.shape != original.shape
                        or result.dtype != original.dtype or result.device != original.device):
                    raise RuntimeError('Reference fallback changed resident storage layout')
                cp.copyto(original, result)
                setattr(state, name, original)


class ResidentAffine:
    """Same native arithmetic, writing only backend-owned state arrays."""
    def __init__(self, executor):
        self.executor = executor

    @property
    def launch_count(self):
        return self.executor.launch_count

    def flow(self, state, chain, forces):
        return self.executor.flow_into(state, chain, forces)

    def box(self, state, chain):
        return self.executor.box_into(state, chain)

    def momentum(self, state, chain, forces):
        return self.executor.momentum_into(state, chain, forces)
