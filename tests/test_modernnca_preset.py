import torch

from masamlp import presets
from masamlp.models import build_model


def test_modernnca_preset_matches_pinned_talent_config():
    # TALENT 39b54024 configs/default/modernNCA.json (all model/training fields).
    params = presets.modernnca_params()
    assert params == dict(model="modernnca", num_embedding="plr-lite", optimizer="adamw",
                         learning_rate=.01, weight_decay=.0002,
                         model_params=dict(dim=128, dropout=.1, d_block=512, n_blocks=0,
                                           temperature=1., sample_rate=.5, n_frequencies=77,
                                           sigma=.04431360576139521, d_num_embedding=34))
    model = build_model("modernnca", params["model_params"], 2, [], 1, params["num_embedding"])
    embedding = model.embedding.num_embedding
    assert embedding.lite and embedding.frequencies.shape == (2, 77)
    assert embedding.weight.shape == (154, 34)
    x = torch.tensor([[.1, .2], [-.3, 1.]])
    phase = 2 * torch.pi * x[..., None] * embedding.frequencies
    reference = torch.relu(torch.cat([phase.cos(), phase.sin()], -1) @ embedding.weight
                           + embedding.bias).flatten(1)
    assert torch.equal(embedding(x), reference)
    params["model_params"]["dim"] = 3
    assert presets.modernnca_params()["model_params"]["dim"] == 128
