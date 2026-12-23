import copy

import numpy as np
import pytest
import torch

from conftest import TINY_PARAMS
from masamlp import MasaClassifier
from masamlp.core.optimizers import muon_param_groups
from masamlp.core.trainer import _build_param_groups, _make_optimizer
from masamlp.models import build_model

MUON_MODELS = {
    **TINY_PARAMS,
    'auxiliary_ordinal': dict(
        parent_num_idx=[0, 1], excluded_num_idx=[2], parent_cat_idx=[0],
        excluded_cat_idx=[1], auxiliary_target_cat_idx=1, auxiliary_class_order=[1, 2, 3],
        auxiliary_hidden_sizes=[8], backbone_params={'hidden_sizes': [8]}),
    'hierarchical_realmlp': dict(
        hierarchies=[dict(feature=0, levels=[dict(values=[0., 1.], counts=[2, 2])])],
        backbone_params={'hidden_sizes': [8]}),
}


@pytest.mark.parametrize('name', sorted(MUON_MODELS))
@pytest.mark.parametrize('num_embedding', [None, 'plr'])
def test_muon_excludes_all_model_heads_embeddings_and_biases(name, num_embedding):
    from masamlp.models.realmlp import NTPLinear

    if name == 'hierarchical_realmlp' and num_embedding is None:
        num_embedding = 'periodic'
    model = build_model(name, MUON_MODELS[name], 3, [4, 4], 1, num_embedding)
    groups = muon_param_groups(model, _build_param_groups(model, [], .01, .03))
    selected = {id(p) for g in groups if g['use_muon'] for p in g['params']}
    expected = set()
    for path, module in model.named_modules():
        # Explicit architecture roles, including both auxiliary branch heads.
        excluded = any(part in ('embedding', 'output_layer', 'ordinal_head')
                       for part in path.split('.')) or isinstance(module, torch.nn.Embedding)
        if excluded:
            assert selected.isdisjoint(id(p) for p in module.parameters()), path
        elif isinstance(module, (torch.nn.Linear, NTPLinear)) or (
                type(module).__name__ == 'BatchEnsembleLinear'):
            if module.weight.ndim == 2:
                expected.add(id(module.weight))
    assert selected == expected
    assert selected.isdisjoint(id(p) for n, p in model.named_parameters()
                               if n.endswith('bias') or p.ndim != 2)
    routed = [id(p) for g in groups for p in g['params']]
    assert len(routed) == len(set(routed)) == len(list(model.parameters()))

def test_muon_only_hidden_matrix_weights_and_roundtrip():
    if not hasattr(torch.optim, 'Muon'):
        pytest.skip('Muon needs newer PyTorch')
    model = build_model('realmlp', {'hidden_sizes': [8], 'num_scaling': True}, 3, [4], 1)
    groups = muon_param_groups(model, _build_param_groups(model, [], .01, .03))
    selected = {id(p) for g in groups if g['use_muon'] for p in g['params']}
    assert selected == {id(model.trunk[0].weight)}
    opt = _make_optimizer('muon', groups, .01, .03, None)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    state = copy.deepcopy(opt.state_dict())
    opt.load_state_dict(state)
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(s['step'] == 2 for s in opt.state.values() if 'step' in s)


@pytest.mark.parametrize('name', ['schedulefree_adamw', 'muon'])
def test_alternative_public_fit_and_serialization(name, tmp_path):
    if name == 'schedulefree_adamw':
        pytest.importorskip('schedulefree')
    elif not hasattr(torch.optim, 'Muon'):
        pytest.skip('Muon needs newer PyTorch')
    x = np.random.default_rng(3).normal(size=(40, 3))
    y = (x[:, 0] > 0).astype(int)
    m = MasaClassifier(model='realmlp', model_params={'hidden_sizes': [8]},
                       optimizer=name, n_epochs=3, device='cpu', amp=False,
                       early_stopping_rounds=4).fit(x, y, eval_set=[(x, y)])
    m.save_model(tmp_path / 'm')
    loaded = MasaClassifier.load_model(tmp_path / 'm')
    np.testing.assert_array_equal(m.predict_proba(x), loaded.predict_proba(x))


def test_schedulefree_requires_no_scheduler_or_ema():
    pytest.importorskip('schedulefree')
    x = np.arange(40).reshape(20, 2)
    for extra in [dict(lr_scheduler='cosine'), dict(ema_decay=.9)]:
        with pytest.raises(ValueError, match='schedulefree'):
            MasaClassifier(optimizer='schedulefree_adamw', n_epochs=1,
                           **extra).fit(x, np.arange(20) % 2)


def test_new_optimizers_reject_coupled_decay():
    for name in ['schedulefree_adamw', 'muon']:
        with pytest.raises(ValueError, match='coupled'):
            _make_optimizer(name, [{'params': [torch.nn.Parameter(torch.ones(2))]}],
                            .01, .1, None, 'coupled')


@pytest.mark.parametrize('name', ['adamw', 'schedulefree_adamw', 'muon'])
def test_gradscaler_skips_entire_nonfinite_optimizer_step_on_cpu(name):
    if name == 'schedulefree_adamw':
        pytest.importorskip('schedulefree')
    if name == 'muon' and not hasattr(torch.optim, 'Muon'):
        pytest.skip('Muon needs newer PyTorch')
    from masamlp.core.optimizers import optimizer_train
    matrix = torch.nn.Parameter(torch.ones(4, 3))
    bias = torch.nn.Parameter(torch.ones(3))
    opt = _make_optimizer(name, [{'params': [matrix], 'use_muon': True},
                                 {'params': [bias], 'use_muon': False}], .01, .02, None)
    scaler = torch.amp.GradScaler('cpu', enabled=True)
    optimizer_train(opt)
    for finite in [True, False, True]:
        opt.zero_grad(set_to_none=True)
        scaler.scale(matrix.square().sum() + bias.square().sum()).backward()
        if not finite:
            bias.grad[0] = float('inf')
        previous = [p.detach().clone() for p in (matrix, bias)]
        previous_state = copy.deepcopy(opt.state_dict())
        scaler.step(opt)
        scaler.update()
        if not finite:
            for p, before in zip((matrix, bias), previous, strict=True):
                torch.testing.assert_close(p, before, atol=0, rtol=0)
            for key, state in previous_state['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, opt.state_dict()['state'][key][name])
        else:
            assert not torch.equal(matrix, previous[0])
            assert not torch.equal(bias, previous[1])


@pytest.mark.parametrize('mode,members', [('loop', 1), ('vectorized', 2)])
def test_schedulefree_evaluation_weights_are_retained(monkeypatch, mode, members):
    pytest.importorskip('schedulefree')
    from masamlp.core import ensemble, trainer
    captured = []
    original = trainer._make_optimizer

    def capture(*args, **kwargs):
        opt = original(*args, **kwargs)
        captured.append(opt)
        return opt

    monkeypatch.setattr(trainer, '_make_optimizer', capture)
    monkeypatch.setattr(ensemble, '_make_optimizer', capture)
    x = np.random.default_rng(4).normal(size=(32, 3))
    y = (x[:, 0] > 0).astype(int)
    m = MasaClassifier(model='realmlp', model_params={'hidden_sizes': [8]},
                       optimizer='schedulefree_adamw', n_epochs=3, device='cpu', amp=False,
                       n_ens=members, ens_mode=mode).fit(x, y)
    assert captured and all(not g['train_mode'] for opt in captured for g in opt.param_groups)
    assert np.isfinite(m.predict_proba(x)).all()


def test_missing_optional_optimizers_fail_explicitly(monkeypatch):
    import sys
    p = torch.nn.Parameter(torch.ones(2, 2))
    monkeypatch.setitem(sys.modules, 'schedulefree', None)
    with pytest.raises(ImportError, match='optimizers'):
        _make_optimizer('schedulefree_adamw', [{'params': [p]}], .01, 0, None)
    monkeypatch.delattr(torch.optim, 'Muon', raising=False)
    with pytest.raises(ImportError, match='torch.optim.Muon'):
        _make_optimizer('muon', [{'params': [p]}], .01, 0, None)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="needs torch.optim.Muon")
@pytest.mark.parametrize("model,params", [
    ("realm", {"k": 2, "hidden_sizes": [8, 8]}),
    ("tabm", {"k": 2, "d": 8, "n_blocks": 2, "variant": "full"}),
])
def test_muon_trains_the_shared_matrices_of_batch_ensembles(model, params):
    from masamlp.core.optimizers import muon_param_groups
    from masamlp.core.trainer import _build_param_groups
    from masamlp.models import build_model

    net = build_model(model, params, 3, [], 1)
    names = {id(p): name for name, p in net.named_parameters()}
    groups = muon_param_groups(net, _build_param_groups(net, [], 0.01))
    muon = {names[id(p)] for g in groups if g["use_muon"] for p in g["params"]}
    assert len(muon) == 2 and all(name.endswith("weight") for name in muon)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="needs torch.optim.Muon")
def test_muon_without_hidden_matrices_is_an_error():
    x = np.random.default_rng(0).normal(size=(20, 3)).astype("float32")
    est = MasaClassifier(model="realmlp", model_params={"hidden_sizes": []}, optimizer="muon",
                         n_epochs=1, device="cpu")
    with pytest.raises(ValueError, match="no hidden weight matrix"):
        est.fit(x, np.arange(20) % 2)
