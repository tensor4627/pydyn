"""Must run in a separate process from PyDyn's Torch-mocking unit suite."""
import json

import cupy as cp
import pytest
import torch

from pydyn.sampling.integrations.pydyn import PyGASForceModel
from pydyn.sampling.integrations.pydyn_checkpoint import save_checkpoint, load_checkpoint
from pydyn.forces.properties import FORCES, VIRIAL, POTENTIAL_ENERGY
from .engine import make_sim, PHYSICAL_ID, ENSEMBLES
from .models import MODES, make_bundle


@pytest.fixture(scope="module", params=MODES)
def artifact(request, tmp_path_factory):
    assert torch.cuda.is_available()
    assert cp.cuda.runtime.getDeviceCount() > 0
    return make_bundle(tmp_path_factory.mktemp(request.param), request.param, device="cuda")[:2]


@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_md_queries_and_exact_restart(artifact, ensemble, tmp_path):
    bundle, config = artifact
    sim, bias, physical = make_sim(bundle.manifest, config, ensemble, tmp_path / "full")
    def query_observer(current):
        calls = bias.runtime.model_calls
        for _ in range(2):
            for prop in (FORCES, VIRIAL, POTENTIAL_ENERGY):
                total = current.ensemble.force_evaluator.compute(current.state, current.conditions, [prop])[prop]
                cp.testing.assert_allclose(total, physical.results[prop] + bias.results[prop], rtol=0, atol=0)
        assert bias.runtime.model_calls == calls
    sim.observers.append(query_observer)
    sim.run(5)
    checkpoint = save_checkpoint(sim, bias, tmp_path / "checkpoint.json", physical_id=PHYSICAL_ID)
    sim.run(5)
    assert bias.runtime.model_calls == 11
    resumed, next_bias, _ = make_sim(bundle.manifest, config, ensemble, tmp_path / "resumed")
    load_checkpoint(resumed, next_bias, checkpoint, physical_id=PHYSICAL_ID)
    resumed.run(5)
    assert next_bias.runtime.model_calls == 5  # Restore uses saved old-state force packet.
    assert resumed.step_count == next_bias.runtime.last_step == 10
    assert resumed.time == sim.time
    for key in ("r", "p", "box"):
        cp.testing.assert_array_equal(getattr(resumed.state, key), getattr(sim.state, key))
    for key in bias.runtime.state:
        torch.testing.assert_close(next_bias.runtime.state[key], bias.runtime.state[key], rtol=0, atol=0)
    for name, ext in sim.state.iter_extensions():
        other = resumed.state.get_extension(name)
        for key, value in vars(ext).items():
            if isinstance(value, cp.ndarray):
                cp.testing.assert_array_equal(value, getattr(other, key))
    if config.mode in ("metad", "wtmetad"):
        assert bias.runtime.state["saved_cv_nums"].item() == 5
    if config.mode == "cvonly":
        assert all(cp.count_nonzero(value).item() == 0 for value in bias.results.values())


def test_unsupported_geometry_and_external_mutation(artifact):
    bundle, config = artifact
    sim, _, _ = make_sim(bundle.manifest, config)
    sim.state.pbc[2] = False
    with pytest.raises(ValueError, match="PBC"):
        sim.initialize()
    sim, bias, _ = make_sim(bundle.manifest, config)
    sim.initialize()
    sim.state.r[0, 0] += 0.01
    with pytest.raises(ValueError, match="Geometry changed"):
        sim.step()
    assert bias.runtime.last_step == 0
    with pytest.raises(RuntimeError, match="[Ff]ailed"):
        sim.step()


def test_bad_checkpoint_and_plugin_registration(artifact, tmp_path, monkeypatch):
    from pydyn import plugins
    from pydyn.plugins import register_plugin, create_force_model
    bundle, config = artifact
    sim, bias, _ = make_sim(bundle.manifest, config)
    sim.run(2)
    path = save_checkpoint(sim, bias, tmp_path / "pair.json", physical_id=PHYSICAL_ID)
    fresh, new_bias, _ = make_sim(bundle.manifest, config)
    with pytest.raises(ValueError, match="mismatch"):
        load_checkpoint(fresh, new_bias, path, physical_id="wrong")
    manifest = json.loads(path.read_text())
    manifest["step"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="steps differ"):
        load_checkpoint(fresh, new_bias, path, physical_id=PHYSICAL_ID)
    monkeypatch.setitem(plugins._PLUGIN_REGISTRIES, "force", {})
    register_plugin(PyGASForceModel)
    model = create_force_model("pygas", artifact=bundle.manifest, config=config,
                               neighbor_list=bias.neighbor_list)
    assert isinstance(model, PyGASForceModel)


def test_stationary_geometry_commits_and_nondefault_streams(artifact):
    bundle, config = artifact
    # CVOnly has stationary geometry; the other modes exercise the same streams.
    sim, bias, _ = make_sim(bundle.manifest, config)
    sim.state.p.fill(0)
    sim.state.r[1, 0] = sim.state.r[0, 0] + 1.1
    initial = sim.state.r.copy()
    with cp.cuda.Stream(non_blocking=True), torch.cuda.stream(torch.cuda.Stream()):
        sim.run(4)
    torch.cuda.synchronize()
    cp.cuda.runtime.deviceSynchronize()
    assert bias.runtime.model_calls == 5 and bias.runtime.last_step == 4
    assert torch.isfinite(bias.runtime.current["cv_now"]).all()
    if config.mode == "cvonly":
        cp.testing.assert_array_equal(sim.state.r, initial)


def test_failed_step_keeps_previous_checkpoint(artifact, tmp_path):
    bundle, config = artifact
    sim, bias, _ = make_sim(bundle.manifest, config)
    sim.run(2)
    path = save_checkpoint(sim, bias, tmp_path / "pair.json", physical_id=PHYSICAL_ID)
    original = path.read_bytes()
    sim.state.box *= 0.1
    with pytest.raises(ValueError):
        sim.step()
    with pytest.raises(RuntimeError, match="complete MD step"):
        save_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)
    assert path.read_bytes() == original
    resumed, other, _ = make_sim(bundle.manifest, config)
    load_checkpoint(resumed, other, path, physical_id=PHYSICAL_ID)
    resumed.step()
    assert resumed.step_count == 3


@pytest.mark.parametrize('ensemble', ('nve', 'nvt'))
def test_pointwise_compiler_sampling_and_cross_mode_restart(artifact, ensemble, tmp_path):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp
    bundle, config = artifact
    def assemble():
        sim, bias, physical = make_sim(bundle.manifest, config, ensemble)
        # Two declared state-only operators exercise free composition with a real
        # sampling hook; no model formula or history implementation is changed.
        program = PointwiseProgram((Store('p', field('p') * exp(-.1 * timestep())),))
        sim.ensemble.op_list[1:1] = [(PointwiseOp(program), .5), (PointwiseOp(program), .5)]
        return sim, bias
    reference, reference_bias = assemble()
    compiled, compiled_bias = assemble()
    report = compiled.prepare()
    assert any(r['kind'] == 'fused_kernel' for r in report['operator_compilation'])
    reference.run(4); compiled.run(4)
    path = save_checkpoint(compiled, compiled_bias, tmp_path / 'compiled.json', physical_id=PHYSICAL_ID)
    resumed, resumed_bias = assemble()
    load_checkpoint(resumed, resumed_bias, path, physical_id=PHYSICAL_ID)
    assert resumed._execution_plan is None
    reference.run(2); compiled.run(2); resumed.run(2)
    for other, bias in ((compiled, compiled_bias), (resumed, resumed_bias)):
        for name in ('r', 'p', 'box'):
            cp.testing.assert_allclose(getattr(other.state, name), getattr(reference.state, name), rtol=0, atol=1e-12)
        for name in reference_bias.runtime.state:
            torch.testing.assert_close(bias.runtime.state[name], reference_bias.runtime.state[name], rtol=0, atol=1e-12)
        for name in ('cv_now', 'bias', 'forces', 'virial'):
            torch.testing.assert_close(bias.runtime.current[name], reference_bias.runtime.current[name], rtol=0, atol=1e-12)
        assert other.step_count == bias.runtime.last_step == 6
