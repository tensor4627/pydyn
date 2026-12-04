"""The compatibility namespaces load pyGAS only when selected."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _run(source):
    result = subprocess.run(
        [sys.executable, "-c", source], cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_bias_namespaces_are_lightweight_without_external_pygas():
    _run("""
import importlib.abc
import sys

class BlockPyGAS(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pygas':
            raise ModuleNotFoundError(name=fullname)

sys.meta_path.insert(0, BlockPyGAS())
import pydyn.bias as current
import pydyn.sampling as legacy
assert current.__all__ == legacy.__all__
assert not {'pygas', 'torch', 'cupy', 'yaml', 'matplotlib'} & sys.modules.keys()

try:
    from pydyn.sampling import BiasRuntime
except ImportError as error:
    assert 'external pyGAS' in str(error), error
else:
    raise AssertionError('Sampling unexpectedly resolved without pyGAS')
""")


def test_active_aliases_forward_and_retired_names_explain_migration():
    _run("""
import sys
from types import ModuleType
from pydyn import bias, sampling

runtime = ModuleType('pygas.runtime')
runtime.BiasRuntime = object()
runtime.SamplingConfig = object()
integration = ModuleType('pygas.pydyn')
integration.PyGASForceModel = object()
integration.save_checkpoint = lambda sim, path, *, physical_id: (sim, path, physical_id)
sys.modules.update({'pygas.runtime': runtime, 'pygas.pydyn': integration})

assert bias.PyGASForceModel is sampling.PyGASForceModel is integration.PyGASForceModel
assert bias.BiasRuntime is sampling.BiasRuntime is runtime.BiasRuntime
from pydyn.bias.runtime import SamplingConfig
from pydyn.sampling.runtime import SamplingConfig as OldSamplingConfig
assert SamplingConfig is OldSamplingConfig is runtime.SamplingConfig
assert sampling.save_checkpoint('sim', 'state.pt', physical_id='model') == ('sim', 'state.pt', 'model')
try:
    sampling.save_checkpoint('sim', 'bias', 'pair.json', physical_id='model')
except TypeError as error:
    assert 'full-step checkpoint file' in str(error), error
else:
    raise AssertionError('Legacy paired-save call was silently accepted')
for name, replacement in [('BiasedForceEvaluator', 'LinearCombinationForceModel'),
                          ('PairedCheckpointWriter', 'Simulation.attach')]:
    try:
        getattr(sampling, name)
    except ImportError as error:
        assert replacement in str(error), error
    else:
        raise AssertionError(name)
""")
