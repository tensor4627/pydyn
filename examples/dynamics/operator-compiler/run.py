"""Compare independent and generated fused operators on a GPU (no model files)."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    import cupy as cp
    from ase.build import bulk
    from pydyn import State, SimulationContext
    from pydyn.dynamics import Simulation
    from pydyn.dynamics.ensembles.base import Ensemble, PositionOp
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

    def assemble():
        state = State().from_atoms(bulk('Cu', 'fcc', a=3.61, cubic=True) * (2, 2, 2))
        state.p = cp.ones((state.N, 3), dtype=cp.float64)
        damping = PointwiseOp(PointwiseProgram((
            Store('p', field('p') * exp(-0.2 * timestep())),
        )), label='Example damping')
        ensemble = Ensemble()
        ensemble.op_list = [(damping, .5), (PositionOp(), 1.), (damping, .5)]
        return Simulation(state=state, context=SimulationContext(), dt=.001,
                          initializer=[], ensemble=ensemble)

    # A mathematical composition example, not an equilibrium thermostat.
    reference, compiled = assemble(), assemble()
    report = compiled.prepare()
    for region in report['operator_compilation']:
        print(region['operator_indices'], region['kind'], region['reason'])
        if 'cuda_source' in region:
            print(region['cuda_source'])
    reference.run(args.steps)
    compiled.run(args.steps)
    cp.testing.assert_allclose(reference.state.r, compiled.state.r, rtol=0, atol=1e-13)
    cp.testing.assert_allclose(reference.state.p, compiled.state.p, rtol=0, atol=1e-13)
    print(f'{args.steps} steps: standalone and fused results agree.')
    compiled.prepare(False)


if __name__ == '__main__':
    main()
