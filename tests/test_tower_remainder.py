"""tower_remainder: additive per-group towers plus the usual dense network."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.core.optimizers import muon_param_groups
from masamlp.models import _MODEL_REGISTRY
from masamlp.models.base import FeatureEmbedding
from masamlp.models.realmlp import RealMLPNet


def _net(**kw):
    embedding = FeatureEmbedding(4, [], num_embedding="pbld", d_num_embedding=4, num_scaling=True)
    return RealMLPNet(embedding, 1, **{
        "hidden_sizes": [12, 8], "tower_groups": [[0, 1], [2, 3]], "tower_remainder": True,
        "tower_hidden_sizes": [6], "zero_init_output": False, "use_parametric_act": True, **kw,
    })


@pytest.mark.parametrize("init_mode", ["ntp", "std+he5"])
@pytest.mark.parametrize("groups", [[[0, 1], [2, 3]], [[0, 1, 2, 3]]])
def test_output_is_the_sum_of_both_parts(init_mode, groups):
    torch.manual_seed(0)
    net = _net(init_mode=init_mode, tower_groups=groups)
    x, c = torch.randn(64, 4), torch.zeros(64, 0, dtype=torch.int64)
    net.data_init(x, c)
    assert len(net.towers) == len(groups)
    assert [m.in_features for m in (net.output_layer, net.remainder_layer)] == [6 * len(groups), 8]
    full = net(x, c)
    torch.nn.init.zeros_(net.remainder_layer.weight)
    torch.nn.init.zeros_(net.remainder_layer.bias)
    towers = net(x, c)
    assert (full - towers).abs().max() > 1e-3
    if len(groups) == 2:  # without the remainder, groups never interact
        a, b = x.clone(), x.clone()
        a[:, :2], b[:, 2:] = 0.3, -0.4
        both = a.clone()
        both[:, 2:] = -0.4
        torch.testing.assert_close(towers - net(a, c), net(b, c) - net(both, c),
                                   atol=1e-5, rtol=1e-4)


def test_every_parameter_is_optimized_once_with_the_right_factors():
    net = _net(first_layer_lr_factor=2.0, bias_lr_factor=0.5)
    seen = [id(p) for g in net.param_groups() for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in net.parameters())
    factor = {id(p): g["lr_factor"] for g in net.param_groups() for p in g["params"]}
    assert factor[id(net.trunk[0].weight)] == factor[id(net.towers[0].trunk[0].weight)] == 2.0
    assert factor[id(net.remainder_layer.bias)] == 0.5


def test_settings_that_need_towers():
    for kw in ({"tower_remainder": True}, {"tower_hidden_sizes": [4]}):
        with pytest.raises(ValueError, match="tower_groups"):
            _net(**{"tower_groups": None, "tower_remainder": False, "tower_hidden_sizes": None,
                    **kw})


@pytest.mark.parametrize("option", ["tower_groups", "first_layer_groups"])
@pytest.mark.parametrize("routing", [
    {}, {"num_embedding": "pbld"}, {"num_embedding": "pbld", "num_embedding_cols": ["d", "b"]},
    {"num_embedding": "ple"}, {"estimate_cols": ["d", "b"]},
    {"num_embedding": "pbld", "num_embedding_idx": [3, 1]},
])
def test_groups_can_name_columns(option, routing):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    df.loc[::5, "c"] = np.nan
    df["few"] = rng.choice(["x", "y", "z"], 120)
    df["many"] = rng.choice([f"v{i}" for i in range(12)], 120)
    y = (df["a"] > 0).astype(int)
    groups = [["a", "few"], ["b", "d"], ["many", "c"]]
    if "num_embedding_idx" in routing:
        groups = [["a", "few", "d"], ["b"], ["many", "c"]]
    params = {"hidden_sizes": [9], option: groups}
    params |= {k: v for k, v in routing.items() if k == "num_embedding_idx"}
    routing = {k: v for k, v in routing.items() if k not in params}
    est = MasaClassifier(
        model="realmlp", model_params=params, n_epochs=1,
        cat_encoding="hybrid", numeric_missing="indicator", device="cpu", n_threads=1, **routing,
    ).fit(df, y)
    # Which inputs change the hidden units of each group?
    net, pre = est.model_, est.preprocessor_

    def hidden(frame):
        x, c = (torch.from_numpy(a) for a in pre.transform(frame))
        h = net.embedding(x, c)
        if option == "tower_groups":
            return [tower(h) for tower in net.towers]
        return list(net.trunk[0](h).split(3, dim=1))

    base = hidden(df)
    for column in df.columns:
        other = df.copy()
        other[column] = df[column].sample(frac=1, random_state=1).to_numpy()
        changed = [not torch.equal(a, b) for a, b in zip(base, hidden(other), strict=True)]
        assert changed == [column in group for group in groups], column


def test_unknown_and_missing_names_in_groups():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 3)), columns=list("abc"))
    y = np.arange(40) % 2
    for groups, match in [([["a", "nope"], ["b", "c"]], "nope"), ([["a"], ["b"]], "partition")]:
        with pytest.raises(ValueError, match=match):
            MasaClassifier(model="realmlp", model_params={"tower_groups": groups},
                           device="cpu").fit(df, y)


def test_vectorized_and_saved(tmp_path):
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(90, 3)), columns=list("abc"))
    y = np.arange(90) % 2
    est = MasaClassifier(
        model="realmlp", n_epochs=2, n_ens=2, ens_mode="vectorized", device="cpu", n_threads=1,
        model_params={"hidden_sizes": [8], "tower_groups": [["a"], ["b", "c"]],
                      "tower_remainder": True},
    ).fit(df, y)
    est.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(df), est.predict_proba(df))


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="needs torch.optim.Muon")
def test_muon_leaves_both_output_layers_to_adamw():
    net = _net()
    groups = muon_param_groups(net, net.param_groups())
    muon = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    names = {n for n, p in net.named_parameters() if id(p) in muon}
    assert "trunk.0.weight" in names
    assert not {"output_layer.weight", "remainder_layer.weight"} & names


@pytest.mark.parametrize("init_mode", ["ntp", "std+he5"])
def test_the_start_value_is_the_prior_alone(init_mode):
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(90, 3)), columns=list("abc"))
    net = MasaClassifier(
        model="realmlp", n_epochs=0, device="cpu", random_state=0,
        model_params={"hidden_sizes": [8], "tower_groups": [["a"], ["b", "c"]],
                      "tower_remainder": True, "zero_init_output": False, "init_mode": init_mode},
    ).fit(df, np.arange(90) % 5 == 0).model_
    assert net.output_layer.bias.item() == pytest.approx(np.log(0.2 / 0.8))
    assert net.remainder_layer.weight.abs().min() > 0
    assert net.remainder_layer.bias.tolist() == [0.0]


@pytest.mark.parametrize("model", ["realmlp", "hierarchical_realmlp", "registered"])
def test_one_group_of_all_columns_takes_the_tower_widths(tmp_path, monkeypatch, model):
    monkeypatch.setitem(_MODEL_REGISTRY, "registered",
                        lambda embedding, out_dim, **own: RealMLPNet(embedding, out_dim, **own))
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(90, 3)), columns=list("abc"))
    levels = [{"values": [0.0, 1.0], "counts": [2, 3]}]

    def fit(**towers):
        params = {"hidden_sizes": [8, 7], "tower_groups": [[2, 0, 1]], **towers}
        if model == "hierarchical_realmlp":
            params = {"backbone_params": params, "hierarchies": [{"feature": 0, "levels": levels}]}
        return MasaClassifier(model=model, model_params=params, num_embedding="pbld",
                              n_epochs=1, device="cpu").fit(df, np.arange(90) % 2)

    def widths(est):
        return [m.weight.shape[1] for m in est.model_.trunk if hasattr(m, "in_features")]

    assert widths(fit()) == [8, 7]
    small = fit(tower_hidden_sizes=[4])
    assert widths(small) == [4] and small.model_.towers is None
    # 0.16 built the dense network with hidden_sizes and saved the unused widths beside it.
    old = fit()
    old.save_model(str(tmp_path / "old"))
    manifest = json.loads((tmp_path / "old" / "manifest.json").read_text())
    for saved in (manifest["params"]["model_params"], manifest["fitted"]["resolved_model_params"]):
        saved.get("backbone_params", saved)["tower_hidden_sizes"] = [4]
    (tmp_path / "old" / "manifest.json").write_text(json.dumps(manifest))
    small.save_model(str(tmp_path / "small"))
    for name, est, expected in (("old", old, [8, 7]), ("small", small, [4])):
        for _ in range(2):
            loaded = MasaClassifier.load_model(str(tmp_path / name))
            assert widths(loaded) == expected
            np.testing.assert_array_equal(loaded.predict_proba(df), est.predict_proba(df))
            loaded.save_model(str(tmp_path / name))
