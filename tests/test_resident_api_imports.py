"""The public resident interface and core preparation avoid optional imports."""
from pathlib import Path
import subprocess
import sys


def test_public_resident_api_and_device_prepare_without_optional_packages():
    source = '''
import importlib.abc
import sys

def optional(name):
    return name.split('.')[0] in ('torch', 'pygas') or name.startswith('pydyn.bias')

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if optional(name):
            raise AssertionError('Core preparation imported ' + name)

sys.meta_path.insert(0, BlockOptional())
from ase.build import bulk
from pydyn import ForceEvaluator, SimulationContext, State
from pydyn.dynamics import Simulation, SimulationHook, VelocityVerlet
from pydyn.dynamics.resident_api import RESIDENT_API_VERSION, ResidentBinding, register_resident_provider
from pydyn.forces import EMTForceModel

def no_match(instance):
    return False

def unused_binding(evaluator, provider):
    raise AssertionError('Unmatched adapter should not be instantiated')

register_resident_provider(EMTForceModel, matches=no_match, binding=unused_binding,
                           key=no_match, hook_type=SimulationHook, trusted_hook=no_match)
assert RESIDENT_API_VERSION == 1 and isinstance(ResidentBinding, type)
state = State().from_atoms(bulk('Cu', 'fcc', a=3.61, cubic=True))
evaluator = ForceEvaluator.from_model(EMTForceModel())
sim = Simulation(state, SimulationContext(), .001, [], VelocityVerlet(evaluator))
for backend in ('auto', 'device'):
    sim.prepare(backend=backend)
    sim.run(1)
assert sim.step_count == 2
assert not any(optional(name) for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', source],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
