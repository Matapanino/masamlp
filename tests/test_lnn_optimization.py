import torch

from masamlp.models.base import FeatureEmbedding
from masamlp.models.lnn import TabularLNN


class LegacyLNN(TabularLNN):
    """Original four independent projections, including the recurrent dropout."""

    def forward(self, x_num, x_cat):
        u = self.input_proj(self.embedding(x_num, x_cat))
        h = self.h0.expand(u.shape[0], -1)
        c = self.cell
        for _ in range(self.n_steps):
            z = c.backbone(torch.cat((u, h), dim=1))
            z = c.dropout(1.7159 * torch.tanh(0.666 * z))
            first = torch.tanh(c.ff1(z))
            second = torch.tanh(c.ff2(z))
            g = torch.sigmoid(c.time_a(z) * 1.0 + c.time_b(z))
            h = first * (1.0 - g) + g * second
        return self.output_layer(self.head_norm(h))


def make(cls, **kwargs):
    return cls(
        FeatureEmbedding(4, [5]), 2, d_hidden=7, n_steps=3, d_backbone=11, dropout=0.25, **kwargs
    )


def test_lnn_packs_four_projections_once_per_unroll(monkeypatch):
    model = make(TabularLNN, fuse_projections=True)
    calls = []
    pack = model.cell.packed_heads

    def counted():
        calls.append(True)
        return pack()

    monkeypatch.setattr(model.cell, "packed_heads", counted)
    x = torch.randn(5, 4)
    cat = torch.zeros(5, 1, dtype=torch.long)
    model(x, cat)
    model(x, cat)
    assert len(calls) == 2


def test_legacy_state_and_seeded_dropout_gradients():
    torch.manual_seed(42)
    old, new = make(LegacyLNN).double(), make(TabularLNN, fuse_projections=True).double()
    new.load_state_dict(old.state_dict(), strict=True)
    expected_head_keys = {
        f"cell.{head}.{field}"
        for head in ("ff1", "ff2", "time_a", "time_b")
        for field in ("weight", "bias")
    }
    assert expected_head_keys <= old.state_dict().keys() == new.state_dict().keys()
    x = torch.randn(8, 4, dtype=torch.double, requires_grad=True)
    cat = torch.randint(0, 5, (8, 1))
    for model in (old, new):
        torch.manual_seed(12)
        logits = model(x, cat)
        grads = torch.autograd.grad(logits.square().sum(), (x, *model.parameters()))
        if model is old:
            reference = logits, grads
        else:
            torch.testing.assert_close(logits, reference[0])
            for grad, expected in zip(grads, reference[1], strict=True):
                torch.testing.assert_close(grad, expected)


def test_compiled_and_vectorized_members_match_independent_calls():
    torch.manual_seed(30)
    members = [make(TabularLNN, fuse_projections=True).eval() for _ in range(2)]
    x = torch.randn(9, 4)
    cat = torch.randint(0, 5, (9, 1))
    params, buffers = torch.func.stack_module_state(members)
    def evaluate(p, b):
        return torch.func.functional_call(members[0], (p, b), (x, cat))

    actual = torch.vmap(evaluate)(params, buffers)
    legacy = make(LegacyLNN).eval()
    expected = []
    for member in members:
        legacy.load_state_dict(member.state_dict())
        expected.append(legacy(x, cat))
    torch.testing.assert_close(actual, torch.stack(expected))
    compiled = torch.compile(members[0], backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, cat), expected[0])


def test_default_preserves_legacy_calls_outputs_and_gradients():
    torch.manual_seed(7)
    old, new = make(LegacyLNN).double(), make(TabularLNN).double()
    new.load_state_dict(old.state_dict())
    x = torch.randn(6, 4, dtype=torch.double, requires_grad=True)
    cat = torch.zeros(6, 1, dtype=torch.long)
    names = ("ff1", "ff2", "time_a", "time_b")
    calls = []
    for name in names:
        getattr(new.cell, name).register_forward_hook(lambda *args, name=name: calls.append(name))
    results = []
    for model in (old, new):
        torch.manual_seed(8)
        out = model(x, cat)
        results.append((out, *torch.autograd.grad(out.sum(), (x, *model.parameters()))))
    for expected, actual in zip(*results, strict=True):
        assert torch.equal(expected, actual)
    assert calls == list(names) * new.n_steps
    calls.clear()
    u = torch.zeros(6, 7, dtype=torch.double)
    new.cell(u, u, t=0.5)
    assert calls == list(names)


def test_legacy_pickled_instance_without_new_attribute_uses_original_path(monkeypatch):
    model = make(TabularLNN)
    del model.fuse_projections
    def unexpected():
        raise AssertionError("Legacy instances must retain the unfused path")

    monkeypatch.setattr(model.cell, "packed_heads", unexpected)
    model(torch.randn(3, 4), torch.zeros(3, 1, dtype=torch.long))
