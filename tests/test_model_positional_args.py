import copy
import inspect

import pytest
import torch

from masamlp.models.base import FeatureEmbedding, TokenEmbedding
from masamlp.models.realm import RealMNet
from masamlp.models.realmlp import RealMLPNet
from masamlp.models.tabm import TabM

# Positional signatures as of 0.14.0; later options are keyword-only.
LEGACY = {
    FeatureEmbedding: "n_num cat_cardinalities num_embedding d_num_embedding n_frequencies sigma "
                      "cat_emb_dim num_scaling num_embedding_idx ple_bins num_input_chunks",
    TokenEmbedding: "n_num cat_cardinalities d_token num_embedding d_num_embedding n_frequencies "
                    "sigma cat_emb_dim num_scaling tokenize_numeric num_embedding_idx",
    RealMLPNet: "embedding out_dim hidden_sizes activation dropout dropout_schedule "
                "use_parametric_act act_lr_factor plr_lr_factor init_mode zero_init_output "
                "scale_position scale_lr_factor first_layer_lr_factor bias_lr_factor "
                "linear_skip_idx linear_skip_lr_factor first_layer_groups tower_groups",
    RealMNet: "embedding out_dim k hidden_sizes activation dropout dropout_schedule "
              "use_parametric_act act_lr_factor plr_lr_factor init_mode zero_init_output "
              "scale_position scale_lr_factor first_layer_lr_factor bias_lr_factor "
              "member_init adapter_std adapter_lr_factor",
    TabM: "embedding out_dim variant k d n_blocks dropout adapter_std first_layer_groups "
          "member_feature_mask brier_coefficient mixture_alpha",
}


@pytest.mark.parametrize("cls", LEGACY)
def test_legacy_positional_signature_and_construction(cls):
    names = LEGACY[cls].split()
    params = inspect.signature(cls).parameters
    assert list(params)[:len(names)] == names
    required = dict(n_num=2, cat_cardinalities=[], d_token=4,
                    embedding=FeatureEmbedding(2, []), out_dim=1)
    kwargs = {name: copy.deepcopy(required[name]) if name in required else params[name].default
              for name in names}
    if cls in (FeatureEmbedding, TokenEmbedding):
        kwargs.update(num_embedding="pbld", d_num_embedding=4, num_embedding_idx=[0])
    else:
        kwargs.update({"d": 8, "k": 2} if cls is TabM else {"hidden_sizes": [8]})
    torch.manual_seed(37)
    positional = cls(*copy.deepcopy(list(kwargs.values())))
    torch.manual_seed(37)
    keyword = cls(**copy.deepcopy(kwargs))
    for key, value in positional.state_dict().items():
        assert torch.equal(value, keyword.state_dict()[key]), key
    if cls is FeatureEmbedding:
        assert positional.d_out == 5
