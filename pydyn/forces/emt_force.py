from ase.calculators.emt import EMT
from .base import ForceModel
from .cache import GEOMETRY_FIELDS
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL
import cupy as cp


class EMTForceModel(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]

    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()

    def __init__(self):
        super().__init__()
        self.calculator = EMT()

    def checkpoint_identity(self):
        from ase import __version__

        if type(self.calculator) is not EMT:
            raise TypeError("EMT calculator replacement requires a custom force provider")
        return {"ase_version": __version__, "parameters": dict(self.calculator.parameters)}

    def cache_parameter_key(self):
        return (id(self.calculator), dict(self.calculator.parameters))

    def invalidate_results(self):
        super().invalidate_results()
        # ASE's tolerant atom comparison must not override our exact decision.
        self.calculator.reset()

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        atoms = state.to_atoms()
        atoms.calc = self.calculator
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = cp.array(atoms.get_potential_energy())
        if FORCES in properties:
            self.results[FORCES] = cp.array(atoms.get_forces())
        if VIRIAL in properties:
            self.results[VIRIAL] = (
                atoms.get_volume() * cp.array(atoms.get_stress(voigt=False)) * -1.0
            )
