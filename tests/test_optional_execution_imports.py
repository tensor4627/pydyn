"""Core MD works when optional integration and Torch imports are unavailable."""
from pathlib import Path
import subprocess
import sys


def test_core_execution_does_not_import_optional_stack():
    source = '''
import importlib.abc
import sys
def optional(fullname):
    return fullname.partition('.')[0] in ('torch', 'pygas') or fullname.startswith(
        ('pydyn.bias', 'pydyn.sampling'))
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if optional(fullname):
            raise AssertionError('Core execution imported optional stack: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from ase.build import bulk
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import VelocityVerlet
from pydyn.forces import ForceEvaluator, EMTForceModel
state = State().from_atoms(bulk('Cu', 'fcc', a=3.61, cubic=True))
evaluator = ForceEvaluator.from_model(EMTForceModel())
sim = Simulation(state, SimulationContext(), .001, [], VelocityVerlet(evaluator))
sim.prepare()
sim.run(1)
assert sim.step_count == 1
assert not any(optional(name) for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', source],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
