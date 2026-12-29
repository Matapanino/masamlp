"""Device resolution and per-device feature gating (AMP, torch.compile)."""

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from masamlp.utils.notices import warn

_KNOWN = ("auto", "cpu", "cuda", "mps", "xla", "tpu")


@functools.lru_cache(maxsize=1)
def _torch_xla():
    """The torch_xla module, or ``None`` when not installed. Cached — the
    import initializes the XLA runtime machinery and is not cheap."""
    try:
        import torch_xla  # noqa: PLC0415 - optional heavyweight dependency

        return torch_xla
    except ImportError:
        return None


def _tpu_env() -> bool:
    """Cheap TPU-environment markers, checked *before* importing torch_xla so
    ``device="auto"`` costs nothing where no TPU could exist."""
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    if "TPU_ACCELERATOR_TYPE" in os.environ or "TPU_WORKER_ID" in os.environ:
        return True
    return os.path.exists("/dev/accel0")


def xla_backend_type() -> str | None:
    """The PJRT backend behind ``device="xla"`` (``"TPU"``, ``"CPU"``, ...),
    or ``None`` when torch_xla is unavailable."""
    if _torch_xla() is None:
        return None
    import torch_xla.runtime as xr  # noqa: PLC0415

    return str(xr.device_type())


def _xla_torch_device() -> torch.device:
    xla = _torch_xla()
    if hasattr(xla, "device"):
        return xla.device()
    import torch_xla.core.xla_model as xm  # noqa: PLC0415 - pre-2.4 fallback

    return xm.xla_device()


def xla_sync_fn():
    """The per-step graph barrier: ``torch_xla.sync`` on current releases,
    ``xm.mark_step`` on older images (Kaggle TPU VMs can lag)."""
    xla = _torch_xla()
    if hasattr(xla, "sync"):
        return xla.sync
    import torch_xla.core.xla_model as xm  # noqa: PLC0415

    return xm.mark_step


def xla_seed(seed: int) -> None:
    """Seed the XLA device RNG (dropout etc.); torch.manual_seed does not
    reach it. No-op without torch_xla."""
    xla = _torch_xla()
    if xla is None:
        return
    if hasattr(xla, "manual_seed"):
        xla.manual_seed(seed)
        return
    import torch_xla.core.xla_model as xm  # noqa: PLC0415

    xm.set_rng_state(seed)


@functools.lru_cache(maxsize=1)
def mps_functional() -> bool:
    """True when MPS is available *and* actually works. Virtualized macOS
    hosts (e.g. GitHub Actions runners) report MPS as available but fail on
    the first allocation, so probe with one."""
    if not torch.backends.mps.is_available():
        return False
    try:
        torch.zeros(1, device="mps")
        return True
    except RuntimeError:
        return False


def resolve_device(device: str | torch.device) -> torch.device:
    """Resolve ``"auto"`` to tpu > cuda > mps > cpu; validate explicit
    choices. ``"xla"`` accepts any PJRT backend (XLA:CPU included — the CI
    vehicle); ``"tpu"`` additionally asserts the backend really is a TPU."""
    if isinstance(device, torch.device):
        return device
    if (
        device not in _KNOWN
        and not device.startswith("cuda:")
        and not device.startswith("xla:")
    ):
        raise ValueError(
            f"Unknown device {device!r}. Expected one of {_KNOWN}, 'cuda:N', or 'xla:N'"
        )
    if device == "auto":
        if _tpu_env() and _torch_xla() is not None:
            return _xla_torch_device()
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_functional():
            return torch.device("mps")
        return torch.device("cpu")
    if device in ("xla", "tpu") or device.startswith("xla:"):
        if _torch_xla() is None:
            raise RuntimeError(
                f"device={device!r} requested but torch_xla is not installed. "
                "Install the torch_xla wheel matching your torch version "
                "(see docs/devices.md)"
            )
        if device == "tpu":
            backend = xla_backend_type()
            if backend != "TPU":
                raise RuntimeError(
                    f"device='tpu' requested but the XLA backend is {backend!r}; "
                    "use device='xla' to accept any XLA backend"
                )
        if device.startswith("xla:"):
            return torch.device(device)
        return _xla_torch_device()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    if device == "mps" and not mps_functional():
        raise RuntimeError("device='mps' requested but MPS is not available or not functional")
    return torch.device(device)


def resolve_device_plan(
    device: str | torch.device, n_members: int
) -> list[torch.device] | None:
    """Per-member device assignment for ensemble-member sharding, or ``None``
    for the single-device path.

    Shards only when there are multiple members, CUDA reports multiple
    devices, and the request is ``"auto"`` or the index-less ``"cuda"`` — an
    explicit ``"cuda:0"``/``"cpu"``/``"mps"``/``torch.device`` opts out.
    Member ``i`` trains on ``cuda:(i % n_gpus)``.
    """
    if n_members <= 1 or not isinstance(device, str) or device not in ("auto", "cuda"):
        return None
    if not torch.cuda.is_available():
        return None
    n_gpus = torch.cuda.device_count()
    if n_gpus <= 1:
        return None
    return [torch.device("cuda", i % n_gpus) for i in range(n_members)]


def module_device(module: torch.nn.Module) -> torch.device:
    """The device a module is resident on (first parameter, falling back to
    buffers for parameter-less models; cpu for stateless ones)."""
    tensor = next(module.parameters(), None)
    if tensor is None:
        tensor = next(module.buffers(), None)
    return tensor.device if tensor is not None else torch.device("cpu")


def _cuda_amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 where the target GPU computes in it. ``torch.cuda.is_bf16_supported()`` also says yes
    to GPUs that emulate it (T4, P100, V100), where it is mostly slower than float32."""
    if torch.version.hip is not None:
        return torch.bfloat16
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def resolve_amp(
    amp: str | bool, device: torch.device, model: torch.nn.Module | None = None
) -> tuple[bool, torch.dtype | None]:
    """Return (enabled, autocast dtype) for mixed-precision training.

    ``"auto"`` enables bf16 on GPUs that compute in it and on XLA (TPUs are
    bf16-native; no GradScaler is ever needed there), and disables AMP on
    CPU/MPS, where it rarely pays off for tabular-sized models. Other GPUs
    (T4, P100, V100) train in float32: fp16 is slower there for most models of
    this size. Models may set another policy with a class attribute ``amp_auto``:
    ``"fp16"`` takes fp16 on those GPUs, for models that were measured to be
    faster and as accurate with it; ``False`` opts out entirely; a dict keys
    the policy by device type (retrieval models use ``{"cuda": False}`` —
    KI-010's autocast slowdown is a CUDA finding; on TPUs bf16 trained
    moderately faster at equivalent rmse, measured on v5e). An explicit
    ``amp=True`` still forces AMP on, in fp16 where there is no bf16.
    """
    if amp is False or amp == "off":
        return False, None
    if amp == "auto":
        policy = getattr(model, "amp_auto", True) if model is not None else True
        if isinstance(policy, dict):
            policy = policy.get(device.type, True)
        if policy is False:
            return False, None
        if device.type == "xla":
            return True, torch.bfloat16
        if device.type != "cuda":
            return False, None
        dtype = _cuda_amp_dtype(device)
        if policy != "fp16" and dtype is not torch.bfloat16:
            return False, None
        return True, dtype
    if amp is True or amp == "on":
        if device.type == "cuda":
            return True, _cuda_amp_dtype(device)
        if device.type == "xla":
            return True, torch.bfloat16
        if device.type == "cpu":
            return True, torch.bfloat16
        warn("AMP is not supported on MPS; training in float32")
        return False, None
    raise ValueError(f"Unknown amp setting {amp!r}. Expected 'auto', True/'on', or False/'off'")


def resolve_predict_amp(amp_predict: str | bool, device: torch.device) -> torch.dtype | None:
    """The autocast dtype for evaluation/prediction, or ``None`` for the
    default fp32 path.

    Prediction precision is a separate contract from training AMP (``amp``
    wraps the training step only), so it gets its own opt-in: ``False`` (the
    default) keeps fp32 everywhere; ``True``/``"on"`` casts to bf16 on
    devices where that is native (XLA/TPU, bf16-capable CUDA, CPU) and warns
    and stays fp32 elsewhere. fp16 prediction is never offered — bf16 keeps
    the fp32 exponent range, fp16 under/overflows on prediction-scale
    outputs."""
    if amp_predict is False or amp_predict == "off":
        return None
    if amp_predict is True or amp_predict == "on":
        if device.type == "xla" or device.type == "cpu":
            return torch.bfloat16
        if device.type == "cuda":
            if _cuda_amp_dtype(device) is torch.bfloat16:
                return torch.bfloat16
            warn(
                "amp_predict=True ignored: this CUDA device has no bf16 support "
                "(fp16 prediction is not offered); predicting in float32",
            )
            return None
        warn(
            f"amp_predict=True is not supported on {device.type}; predicting in float32",
        )
        return None
    raise ValueError(
        f"Unknown amp_predict setting {amp_predict!r}. Expected True/'on' or False/'off'"
    )


def maybe_compile(model: torch.nn.Module, enable: bool, device: torch.device) -> torch.nn.Module:
    """Apply ``torch.compile`` when requested, falling back with a warning.
    XLA devices always run in lazy-tensor mode: the ``openxla`` dynamo
    backend trained ~40% faster but with badly degraded accuracy in the TPU
    v5e verification (ft_transformer rmse 0.20 -> 3.18, research §8), so
    ``compile=True`` is refused there rather than silently miscompiled."""
    if not enable:
        return model
    if device.type == "mps":
        warn("torch.compile is disabled on MPS; running eager")
        return model
    if device.type == "xla":
        warn(
            "torch.compile is disabled on XLA (the openxla backend trained "
            "inaccurately in TPU verification); running in lazy-tensor mode",
        )
        return model
    try:
        return torch.compile(model)
    except Exception as exc:  # pragma: no cover - depends on toolchain
        warn(f"torch.compile failed ({exc!r}); running eager")
        return model


def set_threads(n_threads: int | None) -> None:
    if n_threads is not None:
        torch.set_num_threads(int(n_threads))


_dtype_lock = threading.Lock()
_dtypes_found: list[list[torch.dtype]] = []  # by each fit that runs, in the order they began


@contextmanager
def single_precision() -> Iterator[None]:
    """Make float32 tensors inside, whatever the default dtype of the program is."""
    # The default belongs to the process. Overlapping fits can exit in either order, and the
    # program can change it meanwhile: a fit gives back only what it found itself, or leaves
    # that to the next one that still runs.
    with _dtype_lock:
        found = [torch.get_default_dtype()]
        _dtypes_found.append(found)
        torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        with _dtype_lock:
            at = next(i for i, other in enumerate(_dtypes_found) if other is found)
            del _dtypes_found[at]
            if found[0] != torch.float32:
                if at == len(_dtypes_found):
                    if torch.get_default_dtype() == torch.float32:
                        torch.set_default_dtype(found[0])
                elif _dtypes_found[at][0] == torch.float32:
                    _dtypes_found[at][0] = found[0]


@contextmanager
def preserve_threads(n_threads: int | None = None) -> Iterator[None]:
    """Use ``n_threads`` CPU threads inside, and whatever the process used before after it."""
    before = torch.get_num_threads()
    set_threads(n_threads)
    try:
        yield
    finally:
        if torch.get_num_threads() != before:
            torch.set_num_threads(before)
