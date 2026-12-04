"""Execute the shipped notebook in fresh real-GPU Jupyter kernels."""
import json
import os
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize('profile', ['emt', 'nep_sampling'])
def test_frontend_notebook_run_all(profile, tmp_path):
    nbformat = pytest.importorskip('nbformat')
    NotebookClient = pytest.importorskip('nbclient').NotebookClient
    AsyncKernelManager = pytest.importorskip('jupyter_client').AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    pytest.importorskip('ipykernel')
    root = Path(__file__).resolve().parents[3]
    notebook = nbformat.read(root / 'examples/notebooks/md_frontend.ipynb', as_version=4)
    nbformat.validate(notebook)
    assert all(not cell.get('outputs') and cell.get('execution_count') is None
               for cell in notebook.cells if cell.cell_type == 'code')
    settings = {}
    if profile == 'nep_sampling':
        pytest.importorskip('pygas')
        model = os.getenv('PYDYN_PAIRS_MODEL')
        library = os.getenv('PYDYN_PAIRS_LIBRARY')
        if not model or not library:
            pytest.skip('Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY')
        import torch
        from ase.build import bulk
        from ase.io import write
        from examples.nep_sampling import MeanDistanceUmbrella
        structure = tmp_path / 'gan.xyz'
        write(structure, bulk('GaN', 'wurtzite', a=3.19, c=5.19) * (5, 5, 3))
        artifact = tmp_path / 'original.pt'
        torch.jit.save(torch.jit.script(MeanDistanceUmbrella(2., .2)), str(artifact))
        config = tmp_path / 'sampling.json'
        config.write_text(json.dumps(dict(mode='static', cv_size=1, neighbor_rc=3.,
                                          max_neighbors=64, log_interval=5)))
        settings = dict(STRUCTURE=structure, NEP_MODEL=Path(model).resolve(),
                        NEP_LIBRARY=Path(library).resolve(), PYGAS_MODEL=artifact,
                        SAMPLING_CONFIG=config)
    for cell in notebook.cells:
        if cell.get('id') == 'parameters':
            cell.source = cell.source.replace('PROFILE = "emt"', f'PROFILE = {profile!r}')
            for name, path in settings.items():
                cell.source += f'\n{name} = Path({str(path)!r})\n'
    # Use this exact Python environment, not a user's unrelated default kernel.
    kernels = tmp_path / 'kernels'
    spec = kernels / 'pydyn-test'
    spec.mkdir(parents=True)
    python_path = os.pathsep.join(filter(None, [str(root), os.environ.get('PYTHONPATH')]))
    (spec / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'PyDyn test', 'language': 'python',
        'env': {'PYTHONPATH': python_path},
    }))
    manager = AsyncKernelManager(
        kernel_name='pydyn-test',
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
    )
    # The extra assertion cell is validation only, not part of the shipped example.
    notebook.cells.append(nbformat.v4.new_code_cell('''
assert sim.step_count == STEPS
assert len(records) == STEPS // OBSERVE_EVERY
assert (OUTPUT / "thermo.csv").is_file()
assert (OUTPUT / "final.xyz").is_file()
assert (OUTPUT / "thermodynamics.png").is_file()
assert sim._execution_plan is None
if PROFILE == "nep_sampling":
    assert report["backend"] == "auto" and report["python_boundaries"], report
    assert (OUTPUT / "checkpoint.pt").is_file()
    assert bias.runtime.last_step == STEPS
'''))
    client = NotebookClient(notebook, km=manager, timeout=300,
                            resources={'metadata': {'path': str(tmp_path)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook, tmp_path / f'{profile}.executed.ipynb')
