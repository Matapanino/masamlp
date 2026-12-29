import importlib.util
import warnings

import numpy as np
import pytest
import torch

import masamlp.sklearn as sklearn_mod
from masamlp import make_metric
from masamlp.classifier import MasaClassifier
from masamlp.core.device import (
    mps_functional,
    resolve_amp,
    resolve_device,
    resolve_predict_amp,
)
from masamlp.core.objectives import apply_transform
from masamlp.core.parallel import predict_members_grouped
from masamlp.core.trainer import predict_transformed
from masamlp.data.dataset import TabularData
from masamlp.regressor import MasaRegressor

_KW = dict(n_epochs=10, random_state=0, model_params={"d": 32, "n_blocks": 1})

cuda_available = torch.cuda.is_available()
xla_available = importlib.util.find_spec("torch_xla") is not None
# Functional probe, not is_available(): virtualized macOS CI runners report
# MPS as available but fail on the first allocation.
mps_available = mps_functional()


def test_resolve_device_auto_and_validation():
    dev = resolve_device("auto")
    assert dev.type in ("cuda", "mps", "cpu")
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="Unknown device"):
        resolve_device("gpu")
    if not xla_available:
        # "xla"/"tpu" are known vocabulary; without torch_xla they fail with
        # an install hint rather than an unknown-device error.
        with pytest.raises(RuntimeError, match="torch_xla"):
            resolve_device("xla")
        with pytest.raises(RuntimeError, match="torch_xla"):
            resolve_device("tpu")
    if not cuda_available:
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")


def test_amp_gating():
    cpu = torch.device("cpu")
    assert resolve_amp("auto", cpu) == (False, None)
    enabled, dtype = resolve_amp(True, cpu)
    assert enabled and dtype == torch.bfloat16
    assert resolve_amp(False, cpu) == (False, None)
    with pytest.raises(ValueError, match="amp"):
        resolve_amp("banana", cpu)


def test_amp_auto_policies_on_xla_device_type():
    # Pure-policy checks on a torch.device("xla") handle; no torch_xla needed.
    xla = torch.device("xla")

    class DictPolicy:
        amp_auto = {"cuda": False}  # the retrieval models' policy

    class HardOff:
        amp_auto = False

    assert resolve_amp("auto", xla, DictPolicy()) == (True, torch.bfloat16)
    assert resolve_amp("auto", xla, HardOff()) == (False, None)
    assert resolve_amp("auto", xla) == (True, torch.bfloat16)
    assert resolve_amp(True, xla) == (True, torch.bfloat16)
    if cuda_available:
        cuda = torch.device("cuda")
        assert resolve_amp("auto", cuda, DictPolicy()) == (False, None)


def test_amp_auto_respects_model_policy(monkeypatch):
    import masamlp.core.device as device_mod

    class _NoAmp(torch.nn.Module):
        amp_auto = False

    class _Fp16Too(torch.nn.Module):
        amp_auto = "fp16"

    # The model gate fires before any CUDA API call, so a cuda device object
    # is safe to pass on CUDA-less machines.
    assert resolve_amp("auto", torch.device("cuda"), _NoAmp()) == (False, None)
    # Explicit amp=True overrides the model's auto policy.
    enabled, dtype = resolve_amp(True, torch.device("cpu"), _NoAmp())
    assert enabled and dtype == torch.bfloat16
    # Models without the attribute keep the plain auto behavior.
    assert resolve_amp("auto", torch.device("cpu"), torch.nn.Linear(2, 2)) == (False, None)
    # Without bf16 in the GPU, auto takes fp16 only for a model that asks for it.
    cuda, plain = torch.device("cuda"), torch.nn.Linear(2, 2)
    monkeypatch.setattr(device_mod, "_cuda_amp_dtype", lambda device: torch.float16)
    assert resolve_amp("auto", cuda, plain) == (False, None)
    assert resolve_amp("auto", cuda, _Fp16Too()) == (True, torch.float16)
    assert resolve_amp(True, cuda, plain) == (True, torch.float16)
    monkeypatch.setattr(device_mod, "_cuda_amp_dtype", lambda device: torch.bfloat16)
    for model in (plain, _Fp16Too()):
        assert resolve_amp("auto", cuda, model) == (True, torch.bfloat16)


def test_bf16_is_for_gpus_that_compute_in_it(monkeypatch):
    from masamlp.core.device import _cuda_amp_dtype

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch.version, "hip", None)
    for capability, dtype in (((6, 0), torch.float16), ((7, 5), torch.float16),  # P100, T4
                              ((8, 0), torch.bfloat16), ((8, 9), torch.bfloat16)):  # A100, L4
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device, c=capability: c)
        assert _cuda_amp_dtype(torch.device("cuda")) is dtype
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert _cuda_amp_dtype(torch.device("cuda")) is torch.bfloat16


def test_resolve_predict_amp():
    cpu = torch.device("cpu")
    xla = torch.device("xla")  # pure-policy check; no torch_xla needed
    assert resolve_predict_amp(False, cpu) is None
    assert resolve_predict_amp("off", xla) is None
    assert resolve_predict_amp(True, xla) is torch.bfloat16
    assert resolve_predict_amp("on", cpu) is torch.bfloat16
    with pytest.warns(UserWarning, match="amp_predict"):
        assert resolve_predict_amp(True, torch.device("mps")) is None
    with pytest.raises(ValueError, match="amp_predict"):
        resolve_predict_amp("banana", cpu)


def test_amp_predict_cpu_end_to_end(reg_data):
    # bf16 prediction on CPU: same fitted model, opt-in cast, close outputs.
    X, y, X_test, _ = reg_data
    m = MasaRegressor(device="cpu", **_KW).fit(X, y)
    p32 = m.predict(X_test)
    m.set_params(amp_predict=True)
    p16 = m.predict(X_test)
    assert np.all(np.isfinite(p16))
    np.testing.assert_allclose(p16, p32, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("name", ["identity", "sigmoid", "softmax", "exp"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_output_transforms_compute_in_float32_at_least(name, dtype):
    raw = torch.tensor([[[7.0, -7.0], [9.0, -8.0], [1.5, 0.25]]], dtype=dtype)
    got = apply_transform(raw, name)
    assert got.dtype == torch.float32
    assert torch.equal(got, apply_transform(raw.float(), name))
    assert apply_transform(raw.double(), name).dtype == torch.float64


@pytest.mark.parametrize("path", ["loop", "sharded", "vectorized"])
def test_amp_predict_keeps_very_sure_probabilities_below_one(path, monkeypatch):
    X = np.random.default_rng(0).normal(size=(60, 3))
    y = np.arange(60) % 2
    cpus = [torch.device("cpu")] * 2
    if path == "sharded":
        monkeypatch.setattr(sklearn_mod, "resolve_device_plan", lambda device, n: cpus)
    metric = make_metric(lambda _, p: float(p.max()), name="largest", minimize=True)
    m = MasaClassifier(
        model="grn", model_params={"d": 8, "d_hidden": 8, "n_blocks": 1}, n_epochs=1,
        learning_rate=0.0, n_ens=2, ens_mode="vectorized" if path == "vectorized" else "loop",
        eval_metric=metric, amp_predict=True, device="cpu",
    )
    # The weights make class 1 e**8 times as likely, so the initial logits are about 8.
    weight = np.where(y == 1, 1.0, np.exp(-8.0))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "amp_predict is ignored")  # by vectorized fits
        m.fit(X, y, sample_weight=weight, eval_set=[(X, y)])
    assert all(r["valid_0"]["largest"][0] < 1.0 for r in m.member_evals_results_)
    p16 = m.predict_proba_members(X)[:, :, 0]
    data = TabularData(*map(torch.from_numpy, m.preprocessor_.transform(X)))
    grouped = predict_members_grouped(
        m.models_, data, lambda raw: apply_transform(raw, m.transform_name_), amp_predict=True
    )
    np.testing.assert_array_equal(1.0 - np.stack(grouped, axis=1), p16)
    p32 = m.set_params(amp_predict=False).predict_proba_members(X)[:, :, 0]
    np.testing.assert_allclose(p16, p32, rtol=0.2)


def test_members_on_several_devices_leave_a_training_row_out_of_its_prediction():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(120, 3)), rng.normal(size=120)
    m = MasaRegressor(model="modernnca", n_epochs=1, device="cpu", random_state=0).fit(X, y)
    data = TabularData(*map(torch.from_numpy, m.preprocessor_.transform(X)))
    rows, alone = torch.arange(120), {}
    for given in (rows, None):
        want = predict_transformed(m.model_, data, lambda raw: raw, rows=given)
        grouped = predict_members_grouped(m.models_, data, lambda raw: raw, rows=given)[0]
        np.testing.assert_allclose(grouped, want, rtol=1e-5, atol=1e-6)
        alone[given is None] = grouped
    assert np.abs(alone[True] - alone[False]).max() > 0.1  # the rows were read


def test_amp_auto_model_flags():
    from masamlp.models import FTTransformer, ModernNCA, TabR, build_model
    from masamlp.models.gpt import TabularGPT

    # KI-010 is CUDA-scoped since 0.4.0: bf16 measured exact-and-faster on TPU.
    assert TabR.amp_auto == {"cuda": False}
    assert ModernNCA.amp_auto == {"cuda": False}
    # On a T4 the epoch took .36 to .61 of the time of float32, and no loss was measurably worse.
    for name in ("tabm", "ft_transformer", "tab_transformer"):
        assert build_model(name, None, 3, [4], 1, None).amp_auto == "fp16"
    assert FTTransformer.amp_auto == TabularGPT.amp_auto == "fp16"
    assert not hasattr(build_model("realmlp", None, 3, [4], 1, None), "amp_auto")
    # With messages between rows, fp16 was not measured.
    assert build_model("gnn", {"trunk": "tabm"}, 3, [4], 1, None).amp_auto is True


def test_module_device_falls_back_to_buffers():
    from masamlp.core.device import module_device

    assert module_device(torch.nn.Linear(2, 2)) == torch.device("cpu")

    class _BufferOnly(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("stats", torch.zeros(3))

    assert module_device(_BufferOnly()) == torch.device("cpu")
    assert module_device(torch.nn.Module()) == torch.device("cpu")


def test_n_threads_runs(reg_data):
    X, y, _, _ = reg_data
    m = MasaRegressor(device="cpu", n_threads=1, **_KW).fit(X, y)
    assert np.isfinite(m.predict(X)).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not mps_available, reason="MPS not available"))])  # fmt: skip
@pytest.mark.parametrize("model", ["resnet", "modernnca"])
def test_predict_moves_one_block_at_a_time(device, model, reg_data, monkeypatch):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(model=model, device=device, n_ens=2, n_epochs=1, batch_size=64).fit(X, y)
    x_num, x_cat = m.preprocessor_.transform(X_test)
    host = TabularData(torch.from_numpy(x_num), torch.from_numpy(x_cat))
    resident = host.to(torch.device(device))
    want = [predict_transformed(net, resident, lambda raw: raw, 7) for net in m.models_]
    blocks = []
    m.model_.register_forward_pre_hook(lambda _, args: blocks.append(args[0]))
    monkeypatch.setattr(TabularData, "to", lambda *_: pytest.fail("the whole table was moved"))
    got = m.set_params(eval_batch_size=7).predict(X_test)
    np.testing.assert_array_equal(got, m._inverse_target()(np.mean(want, axis=0)))
    assert max(len(block) for block in blocks) == 7
    assert {block.device.type for block in blocks} == {device}
    # In a thread of its own, a matrix product may round its last bit another way.
    grouped = predict_members_grouped(m.models_, host, lambda raw: raw, 7)
    np.testing.assert_allclose(grouped, want, rtol=1e-5, atol=1e-6)


def test_n_threads_holds_for_fit_and_predict_and_for_nothing_else(tmp_path, reg_data):
    X, y, _, _ = reg_data
    used = []

    class Watched(torch.nn.Identity):
        def forward(self, x):
            used.append(torch.get_num_threads())
            return x

    before = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        m = MasaRegressor(device="cpu", n_threads=2, model_params={"d": 8}, n_epochs=1).fit(
            X, y, callbacks=[lambda info: used.append(torch.get_num_threads())]
        )
        assert used == [2] and torch.get_num_threads() == 3
        m.save_model(tmp_path / "m")
        for est in (m, MasaRegressor.load_model(tmp_path / "m")):
            est.model_.head_norm = torch.nn.Sequential(est.model_.head_norm, Watched())
            used.clear()
            est.predict(X)
            assert used == [2] and torch.get_num_threads() == 3

        def fail(info):
            used.append(torch.get_num_threads())
            raise RuntimeError("out of luck")

        used.clear()
        with pytest.raises(RuntimeError, match="out of luck"):
            m.fit(X, y, callbacks=[fail])
        assert used == [2] and torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_compile_flag_smoke(reg_data):
    X, y, _, _ = reg_data
    m = MasaRegressor(device="cpu", compile=True, n_epochs=3, random_state=0,
                      model_params={"d": 32, "n_blocks": 1})
    m.fit(X, y)
    assert np.isfinite(m.predict(X)).all()


@pytest.mark.skipif(not cuda_available, reason="CUDA not available")
def test_cpu_cuda_parity(reg_data):
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(**{**_KW, "device": "cpu", "n_epochs": 30}).fit(X, y)
    p_cpu = m.predict(X_test)
    # Inference parity: the same fitted weights must predict (near-)identically
    # on CUDA. Training trajectories, by contrast, drift apart across devices
    # (float accumulation order compounds over steps — see docs/devices.md),
    # so cross-device *training* is compared on quality, not values.
    m.device = "cuda"
    np.testing.assert_allclose(p_cpu, m.predict(X_test), atol=1e-4, rtol=1e-4)

    m_gpu = MasaRegressor(
        **{**_KW, "device": "cuda", "amp": False, "n_epochs": 30}
    ).fit(X, y)
    baseline = float(np.sqrt(np.mean((y_test - y.mean()) ** 2)))
    rmse_cpu = float(np.sqrt(np.mean((p_cpu - y_test) ** 2)))
    rmse_gpu = float(np.sqrt(np.mean((m_gpu.predict(X_test) - y_test) ** 2)))
    assert rmse_cpu < 0.8 * baseline and rmse_gpu < 0.8 * baseline
    assert abs(rmse_cpu - rmse_gpu) < 0.1 * baseline


@pytest.mark.skipif(not mps_available, reason="MPS not available")
def test_mps_smoke(reg_data):
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(device="mps", n_epochs=20, random_state=0,
                      model_params={"d": 32, "n_blocks": 1}).fit(X, y)
    rmse = float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    baseline = float(np.sqrt(np.mean((y_test - y.mean()) ** 2)))
    assert rmse < baseline


def test_overlapping_single_precision_restores_first_dtype():
    # The first fit exits while the second is still inside the context.
    from masamlp.core.device import single_precision

    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        first, second = single_precision(), single_precision()
        first.__enter__()
        second.__enter__()
        first.__exit__(None, None, None)
        during = torch.get_default_dtype()
        second.__exit__(None, None, None)
        assert during == torch.float32
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(before)


def test_single_precision_after_the_program_changed_the_default():
    from masamlp.core.device import single_precision

    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with single_precision():
            torch.set_default_dtype(torch.float64)
            with single_precision():  # a second fit, in another thread
                assert torch.get_default_dtype() == torch.float32
        assert torch.get_default_dtype() == torch.float64
        torch.set_default_dtype(torch.float32)
        with single_precision():
            torch.set_default_dtype(torch.float64)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(before)


@pytest.mark.parametrize("outer_ends_first", [False, True])
def test_a_block_in_double_precision_during_a_fit(outer_ends_first):
    from masamlp.core.device import single_precision

    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        outer, inner = single_precision(), single_precision()
        outer.__enter__()
        torch.set_default_dtype(torch.float64)  # the program, for a while
        inner.__enter__()
        assert torch.get_default_dtype() == torch.float32
        if outer_ends_first:
            outer.__exit__(None, None, None)
            assert torch.get_default_dtype() == torch.float32
        inner.__exit__(None, None, None)
        assert torch.get_default_dtype() == torch.float64  # the block goes on
        torch.set_default_dtype(torch.float32)
        if not outer_ends_first:
            outer.__exit__(None, None, None)
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(before)
