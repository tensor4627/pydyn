"""Four checked SIB steps with an interfacial DMI or loaded eager SOC field."""
import argparse
import importlib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factory', help='optional module:callable returning an already loaded eager HOTPP model')
    parser.add_argument('--cutoff', type=float, default=3., help='original HOTPP input cutoff in Angstrom')
    args = parser.parse_args()
    import cupy as cp
    from pydyn import State, SimulationContext
    from pydyn.state import SpinExtension
    from pydyn.forces import InterfacialDMIForceModel, ForceEvaluator
    from pydyn.dynamics.ensembles.spin import SIBSpinOp

    state = State(r=cp.asarray([[0.,0.,0.],[2.5,0.,0.],[0.,0.,1.],[2.5,0.,1.]]),
                  p=cp.zeros((4,3)), m=cp.ones(4), box=cp.eye(3)*10,
                  atomic_number=cp.asarray([26,26,13,13]), pbc=cp.zeros(3,dtype=bool),
                  extensions=[SpinExtension(cp.asarray([[1.,0.,0.],[0.,0.,1.],[0.,0.,0.],[0.,0.,0.]]))])
    mask = state.spin.magnitude > .01
    provider = InterfacialDMIForceModel([[0,1]], normals=[0.,0.,1.],
                                        J=.001, D0=.00055, magnetic_mask=mask)
    if args.factory:
        from pydyn.forces import EagerSOCMiaoForceModel
        from pydyn.neighbors import SmallCellNeighborList
        module, name = args.factory.split(':')
        loaded_model = getattr(importlib.import_module(module), name)()
        provider = EagerSOCMiaoForceModel(SmallCellNeighborList(args.cutoff), loaded_model,
                                         cutoff=args.cutoff, magnetic_mask=mask)
    op = SIBSpinOp(ForceEvaluator.from_model(provider), alpha_t=.1)
    cp.random.seed(20261020)
    nominal = state.spin.magnitude.copy()
    for _ in range(4):
        op.apply(state, SimulationContext(target_temp=0.), .001)  # ps
    cp.testing.assert_array_equal(state.spin.magnitude, nominal)
    cp.testing.assert_array_equal(state.spin.spins[~mask], cp.zeros((2,3)))
    assert bool(cp.isfinite(state.spin.spins).all())
    print('4 SIB steps: dt=0.001 ps, alpha=0.1, T=0 K; finite, markers zero')
    print(cp.asnumpy(state.spin.spins))


if __name__ == '__main__':
    main()
