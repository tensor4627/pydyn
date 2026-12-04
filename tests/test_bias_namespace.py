"""Legacy imports preserve module identity and packaged resources lazily."""
from pathlib import Path
import subprocess
import sys


def test_lightweight_bias_namespace_and_legacy_resources():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', "from importlib import import_module, resources\nimport sys\nimport pydyn.bias as canonical\nimport pydyn.sampling as legacy\nassert canonical.__all__ == legacy.__all__\nassert not any(name in sys.modules for name in ('torch', 'cupy', 'yaml', 'matplotlib'))\nfor suffix in ('entrypoints', 'tools'):\n    alias = import_module('pydyn.sampling.' + suffix)\n    module = import_module('pydyn.bias.' + suffix)\n    assert alias is module\n    assert module.__spec__.name == 'pydyn.bias.' + suffix\nhtml = resources.files('pydyn.sampling.tools').joinpath('cv_bias_gui', 'index.html')\nassert html.is_file()\nassert resources.files('pydyn.bias.tools').joinpath('cv_bias_gui', 'index.html') == html\nassert not any(name in sys.modules for name in ('torch', 'cupy', 'yaml', 'matplotlib'))\n"],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
