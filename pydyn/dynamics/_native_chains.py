"""Prepared whole-chain loops with the original validation and CuPy reduction."""
from types import SimpleNamespace
import cupy as cp
from .ensembles import nhc
from ..constants import Constants


def compile_nodes(sim, module):
    from ._execution import function
    if not hasattr(module, 'ChainExecutor'):
        return {}
    nodes={}
    for index in (0,1,8,9):
        op,scale=sim.ensemble.op_list[index]
        originals=nhc._NATIVE_CHAIN_ORIGINALS.get(type(op))
        if originals is None or any(function(getattr(op,name,None)) is not original
                                    for name,original in originals.items()):
            continue
        thermostat=type(op) is nhc.NoseHooverChainThermostatOp
        loops=op.tloop if thermostat else op.ploop
        length=op.tchain if thermostat else op.pchain
        if (type(loops) is not int or type(length) is not int
                or not 1<=loops<=1024 or not 1<=length<=1024):
            continue
        times=[coeff*(sim.dt*scale)/loops for _ in range(loops) for coeff in nhc.FOURTH_ORDER_COEFFS]
        executor=module.ChainExecutor(sim.state.N,length,times)
        warm=module.ChainExecutor(2,length,times)
        if thermostat:
            dummy=SimpleNamespace(N=2,p=cp.ones((2,3)),m=cp.ones(2))
            chain=SimpleNamespace(eta=cp.zeros(length+1),p_eta=cp.zeros(length+1),Q=cp.ones(length+1))
            warm.thermostat(dummy,chain,6.,Constants.kB*300,Constants.mv2_to_e)
            apply=_thermostat(op,executor,times)
        else:
            count=len(op.config.components)
            chain=SimpleNamespace(xi=cp.zeros(length+1),p_xi=cp.zeros(length+1),R=cp.ones(length+1),
                box_p=cp.zeros(count),W=cp.ones(count),pressure_dof=op.config.pressure_dof)
            warm.barostat(chain,Constants.kB*300)
            apply=_barostat(op,executor,times)
        apply.chain_executor=executor
        nodes[index]=apply
    cp.cuda.get_current_stream().synchronize()
    return nodes


def _thermostat(op, executor, times):
    def apply(state,context,dt):
        # Same per-apply checks as the reference; array contents remain live.
        op._validate_target_temperature(context)
        op._validate_runtime_domain(state)
        chain=state.get_extension(op.thermostat_descriptor,required=True)
        dof=op._degrees_of_freedom(state,context)
        expected=op._make_extension(Q=None,eta=None,p_eta=None,context=context,dof=dof)
        if not isinstance(chain,expected.__class__) or not chain.configure_same_as(expected):
            raise ValueError('Existing thermostat extension does not match '+op.__class__.__name__+' configuration')
        op._validate_chain_structure(chain)
        kt=Constants.kB*context.target_temp
        if not executor.thermostat(state,chain,dof,kt,Constants.mv2_to_e):
            for dt_sub in times:op._integrate_step(state,chain,kt,dof,dt_sub)
    return apply


def _barostat(op, executor, times):
    def apply(state,context,dt):
        chain=state.get_extension('mttk_barostat',required=True)
        if not executor.barostat(chain,Constants.kB*context.target_temp):
            for dt_sub in times:op._integrate_step(state,context,dt_sub)
    return apply
