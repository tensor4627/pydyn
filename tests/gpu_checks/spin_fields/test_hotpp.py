"""Optional real SOCSpinMiaoNet with identical weights and ASE/FP64 oracle."""
import copy

import cupy as cp
import numpy as np
import pytest
import torch

hotpp = pytest.importorskip('hotpp')
from hotpp.entrypoints.train import DefaultPara, update_dict, get_model
from hotpp.utils import EnvPara
from pydyn import SimulationContext
from pydyn.forces import EagerSOCMiaoForceModel, MiaoForceModel
from pydyn.forces.properties import FORCES, MAGNETIC_ENERGY, MAGNETIC_FORCES, SPIN_TORQUES, VIRIAL
from pydyn.neighbors import SmallCellNeighborList
from tools.validate_spin_fields import ase_oracle, short_sib
from test_eager_soc import state_for, evaluate


@pytest.fixture
def eager_model():
    names = dict(FLOAT_PRECISION=torch.float32, ELEMENTS=[13,26], ELEMENT_MODE='none',
                 CONV_MODE='node_j', EDGE_UPDATE_MODE='no_update', SHARE_RADIAL_PARA=False)
    old = {k:getattr(EnvPara, k) for k in names}
    try:
        for k,v in names.items(): setattr(EnvPara, k, v)
        torch.manual_seed(20261020)
        cfg = copy.deepcopy(DefaultPara)
        update_dict(cfg, {'device':'cpu', 'cutoff':3., 'minSpin':0., 'maxSpin':3.,
                         'Model':{'net':'spinmiao', 'Spin':True, 'soc':True, 'nEmbedding':4,
                                  'nHidden':4, 'nLayer':1, 'nSpinLayer':1, 'maxRWay':1,
                                  'maxMWay':1, 'maxOutWay':1, 'eleMode':'none',
                                  'RadialLayer':{'type':'besselMLP', 'nBasis':3, 'nHidden':[4]},
                                  'SpinRadialLayer':{'type':'linearChebyshev'}},
                         'Train':{'targetProp':['energy','magnetic_forces']}})
        model = get_model(cfg, [13,26], 0., [0.,0.], .002, 2.)
        # Eager training modules do not carry exported cutoff metadata.
        yield model
    finally:
        for k,v in old.items(): setattr(EnvPara,k,v)


def provider(model):
    return EagerSOCMiaoForceModel(SmallCellNeighborList(3.), model, cutoff=3.)


def test_same_weights_ase_fp64_and_raw_moment_finite_difference(eager_model):
    state = state_for()
    state.spin.vector[:2] = cp.asarray([[.5,.3,.6],[-.1,.7,.2]])
    p = provider(eager_model)
    out = evaluate(p,state)
    fp32 = ase_oracle(copy.deepcopy(p.model),state,3.)
    fp64 = ase_oracle(copy.deepcopy(p.model).double(),state,3.,torch.float64)
    for k in (MAGNETIC_ENERGY,MAGNETIC_FORCES):
        np.testing.assert_allclose(cp.asnumpy(out[k]),fp32[k],atol=1e-8,rtol=5e-5)
        np.testing.assert_allclose(cp.asnumpy(out[k]),fp64[k],atol=1e-7,rtol=2e-4)
    # Independent central differences of raw m, including radial perturbations.
    h=.002
    for i,axis in [(0,0),(0,2),(1,1)]:
        original=float(state.spin.vector[i,axis]); delta=h/float(state.spin.magnitude[i])
        state.spin.vector[i,axis]=original+delta
        ep=float(evaluate(p,state)[MAGNETIC_ENERGY])
        state.spin.vector[i,axis]=original-delta
        em=float(evaluate(p,state)[MAGNETIC_ENERGY])
        state.spin.vector[i,axis]=original
        assert -(ep-em)/(2*h)==pytest.approx(float(out[MAGNETIC_FORCES][i,axis]),abs=1e-7)
    short_sib(p,state_for())


def test_wider_neighbor_search_matches_empty_model_graph(eager_model):
    state = state_for()
    state.r[...] = cp.asarray([[0., 0., 0.], [3.3, 0., 0.], [0., 3.4, 0.]])
    state.spin.vector[:2] = cp.asarray([[.5, .3, .6], [-.1, .7, .2]])
    neighbors = SmallCellNeighborList(4.)
    assert neighbors.find_neighbor(state)[0].size == 4
    soc = EagerSOCMiaoForceModel(neighbors, eager_model, cutoff=3.)
    actual = evaluate(soc, state)
    reference = ase_oracle(copy.deepcopy(soc.model), state, 3.)
    for field in (MAGNETIC_ENERGY, MAGNETIC_FORCES):
        np.testing.assert_allclose(cp.asnumpy(actual[field]), reference[field], atol=1e-8, rtol=5e-5)


@pytest.mark.parametrize("warmup", [(SPIN_TORQUES,), (FORCES, VIRIAL)], ids=["direction", "geometry"])
def test_torchscript_full_magnetic_force_after_warmup(eager_model, tmp_path, warmup):
    exported = copy.deepcopy(eager_model).eval().requires_grad_(False)
    exported.register_buffer("cutoff", torch.tensor(3., dtype=torch.float64))
    model_path = tmp_path / "soc.pt"
    torch.jit.script(exported).save(str(model_path))
    scripted = MiaoForceModel(SmallCellNeighborList(3.), str(model_path), spin=True)
    state = state_for()
    context = SimulationContext()
    expected = evaluate(provider(eager_model), state)[MAGNETIC_FORCES]
    assert float(cp.max(cp.abs(cp.sum(expected[:2] * state.spin.vector[:2], axis=1)))) > 1e-7

    with torch.jit.optimized_execution(True):
        for _ in range(5):
            scripted.invalidate_results()
            scripted.compute(state, context, list(warmup))
        scripted.compute(state, context, [MAGNETIC_FORCES])
    cp.testing.assert_allclose(scripted.results[MAGNETIC_FORCES], expected, atol=1e-8, rtol=5e-5)


@pytest.mark.parametrize('reflection',[False,True])
def test_o3_permutation_geometry_aba_and_independent_instances(eager_model,reflection):
    state=state_for()
    state.spin.vector[:2]=cp.asarray([[.5,.3,.6],[-.1,.7,.2]])
    p=provider(eager_model)
    base=evaluate(p,state)
    q,_=np.linalg.qr(np.random.default_rng(17).normal(size=(3,3)))
    if (np.linalg.det(q)<0)!=reflection: q[:,0]*=-1
    changed=state.copy()
    changed.r=state.r@cp.asarray(q.T)+cp.asarray([.2,-.7,.5])
    changed.box=state.box@cp.asarray(q.T)
    changed.spin.vector=state.spin.vector@cp.asarray(np.linalg.det(q)*q.T)
    other=provider(eager_model)
    transformed=evaluate(other,changed)
    np.testing.assert_allclose(float(transformed[MAGNETIC_ENERGY]),float(base[MAGNETIC_ENERGY]),atol=1e-8)
    for k in (MAGNETIC_FORCES,SPIN_TORQUES):
        cp.testing.assert_allclose(transformed[k],base[k]@cp.asarray(np.linalg.det(q)*q.T),atol=1e-7,rtol=2e-4)
    perm=np.asarray([2,0,1])
    for name in ('r','p','m','atomic_number'): setattr(changed,name,getattr(changed,name)[perm].copy())
    for name in ('vector','magnitude','inv_magnitude'): setattr(changed.spin,name,getattr(changed.spin,name)[perm].copy())
    permuted=evaluate(other,changed)
    cp.testing.assert_allclose(permuted[MAGNETIC_FORCES],transformed[MAGNETIC_FORCES][perm],atol=1e-8)
    # Evaluating another geometry and returning A must rebuild fresh features.
    state.r[1,0]=2.5
    evaluate(p,state)
    state.r[1,0]=1.
    again=evaluate(p,state)
    cp.testing.assert_array_equal(again[MAGNETIC_FORCES],base[MAGNETIC_FORCES])
