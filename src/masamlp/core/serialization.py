"""Directory-format save/load.

Layout: ``manifest.json`` (params + fitted metadata) and the folder that it names,
which every save makes anew, with ``preprocessor.json`` /
``preprocessor.npz`` (scaling and category state), and ``model_state.pt`` (a
plain tensor state_dict, loaded with ``weights_only=True`` — no pickle
execution on load). Custom objective/metric objects are intentionally not
serialized: prediction only needs the stored output transform; refitting a
loaded estimator requires re-setting them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import numpy as np
import torch

from masamlp.core.device import single_precision
from masamlp.core.snapshots import networks
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.models import build_model
from masamlp.utils.notices import warn
from masamlp.utils.random import preserve_rng
from masamlp.utils.validation import as_list

_MANIFEST = "manifest.json"
_PRE_JSON = "preprocessor.json"
_PRE_NPZ = "preprocessor.npz"
_STATE = "model_state.pt"


def _json_default(value: Any) -> Any:
    """Store NumPy scalars, including nested settings, as plain numbers.

    Do not make arbitrary objects serializable: custom objective/metric
    parameters must retain the existing drop-and-warn behavior.
    """
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_safe_params(params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    safe: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in params.items():
        try:
            json.dumps(value, default=_json_default)
        except TypeError:
            dropped.append(key)
        else:
            safe[key] = value
    return safe, dropped


@contextmanager
def replacing(path: str | os.PathLike[str]) -> Iterator[Path]:
    """A new folder in ``path`` for the files of a model. When all are complete, the manifest of
    ``path`` is replaced by theirs, which names the folder. So ``path`` holds the old model or the
    new one, never a mixture, whatever interrupts a save or runs beside it."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / f"files-{uuid.uuid4().hex[:12]}"
    folder.mkdir()
    unused = folder
    try:
        yield folder
        manifest = json.loads((folder / _MANIFEST).read_text())
        (folder / _MANIFEST).write_text(json.dumps({**manifest, "files": folder.name}, indent=2))
        for file in folder.rglob("*"):
            if file.is_file():
                with open(file, "rb+") as opened:
                    os.fsync(opened.fileno())  # on disk before the manifest names it
        before, unused = _folder_in_use(out), None  # both stay if it is unclear which one counts
        try:
            os.replace(folder / _MANIFEST, out / _MANIFEST)
            unused = before
        except OSError:  # a network drive can report one after it moved the file
            raise
        except BaseException:  # interrupted, just before the file was moved or just after
            with suppress(OSError):
                if _folder_in_use(out) == folder:
                    unused = before
                elif _is_there(folder / _MANIFEST):
                    unused = folder
            raise
    finally:
        if unused == out:  # as before 0.18
            for name in (_PRE_JSON, _PRE_NPZ, _STATE):
                with suppress(OSError):
                    (out / name).unlink()
        elif unused is not None:
            shutil.rmtree(unused, ignore_errors=True)


def _is_there(file: Path) -> bool:
    """Unlike ``Path.exists``, with an error if it cannot be told."""
    try:
        file.stat()
    except FileNotFoundError:
        return False
    return True


def reading(path: str | os.PathLike[str], read: Callable[[dict[str, Any], Path], Any]) -> Any:
    """``read(manifest, folder)`` of a saved model, again if a save replaced it meanwhile."""
    manifest, folder = read_manifest(path)
    while True:
        try:
            return read(manifest, folder)
        except OSError:  # not found, or on a network drive or on Windows another one
            manifest, now = read_manifest(path)
            if now == folder:
                raise
            folder = now


def read_manifest(path: str | os.PathLike[str]) -> tuple[dict[str, Any], Path]:
    """The manifest of a saved model and the folder of its files: before 0.18, its own."""
    manifest = json.loads((Path(path) / _MANIFEST).read_text())
    return manifest, Path(path) / manifest.get("files", ".")


def _folder_in_use(out: Path) -> Path | None:
    """The folder that the manifest in ``out`` names, if it is one of this library."""
    try:
        manifest, folder = read_manifest(out)
        ours = manifest["library"] == "masamlp"
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    ours = ours and (folder == out or re.fullmatch(r"files-[0-9a-f]{12}", manifest["files"]))
    return folder if ours else None


def save_model_dir(est: Any, out: Path) -> None:
    from masamlp import __version__

    params = est.get_params()
    if isinstance(params.get("class_weight"), dict):
        # As pairs: the keys of a JSON object are strings, class labels need not be.
        params["class_weight"] = list(params["class_weight"].items())
    for name in ("categorical_features", "snapshots", "times"):
        value = params.get(name)
        if value is not None and not isinstance(value, str):  # an array or pd.Index, for example
            params[name] = as_list(value)
    params, dropped = _json_safe_params(params)
    # A loaded model that is saved again still lacks what the first save dropped.
    dropped += [name for name in est._missing_params() if name not in dropped]
    if "model_params" in dropped:
        raise ValueError(
            "model_params must be JSON-serializable (plain scalars) to save the model"
        )
    if dropped:
        warn(
            f"Parameters {dropped} are custom objects and were not serialized; "
            "the loaded model can predict, but refitting requires re-setting them",
        )

    x_num_width, _ = est.preprocessor_.transform_width()
    fitted: dict[str, Any] = {
        "n_features_in": est.n_features_in_,
        "feature_names_in": [str(n) for n in est.feature_names_in_],
        "out_dim": est.out_dim_,
        "transform_name": est.transform_name_,
        "n_num": x_num_width,
        "cat_cardinalities": est.preprocessor_.cat_cardinalities_,
        "resolved_model_params": est.resolved_model_params_,
        "best_iteration": est.best_iteration_,
        "best_score": est.best_score_,
        "evals_result": est.evals_result_,
        "batch_size": getattr(est, "batch_size_", est.batch_size),
        "used_init_model": getattr(est, "used_init_model_", False),
        "used_sample_weight": getattr(est, "used_sample_weight_", False),
        "used_ple_bins": getattr(est, "used_ple_bins_", False),
    }
    for key in ("best_iterations", "best_scores", "diverged_at", "member_evals_results"):
        fitted[key] = getattr(est, f"{key}_", None)
    weights = getattr(est, "snapshot_weights_", None)
    if weights is not None:  # as pairs: the keys of a JSON object are strings
        weights = [list(member.items()) for member in weights]
    fitted["snapshot_weights"] = weights
    # Members of one architecture share the entry above; only a mixed
    # ensemble needs its own list to be rebuilt.
    member_params = getattr(est, "resolved_member_model_params_", None)
    if member_params is not None and any(p != member_params[0] for p in member_params[1:]):
        fitted["resolved_member_model_params"] = member_params
    elif member_params is not None:
        fitted["resolved_model_params"] = member_params[0]
    if hasattr(est, "classes_"):
        fitted["classes"] = np.asarray(est.classes_).tolist()
        dtype = est.classes_.dtype
        # NumPy cannot read the name of its StringDType back: these load as "U".
        fitted["classes_dtype"] = None if dtype.kind == "T" else dtype.str
    if getattr(est, "target_mean_", None) is not None:
        fitted["target_mean"] = est.target_mean_.tolist()
        fitted["target_std"] = est.target_std_.tolist()
    if getattr(est, "target_min_", None) is not None:
        fitted["target_min"] = est.target_min_.tolist()
        fitted["target_max"] = est.target_max_.tolist()
    if getattr(est.model_, "has_candidates", False):
        model = est.model_
        fitted["candidate_shapes"] = {
            "x_num": list(model.cand_x_num.shape),
            "x_cat": list(model.cand_x_cat.shape),
            "y": list(model.cand_y.shape),
            "y_dtype": str(model.cand_y.dtype).removeprefix("torch."),
        }
    members = getattr(est, "models_", None) or [est.model_]
    fitted["n_members"] = len(members)

    manifest = {
        "library": "masamlp",
        "version": __version__,
        "estimator": type(est).__name__,
        "params": params,
        "dropped_params": dropped,
        "fitted": fitted,
    }
    (out / _MANIFEST).write_text(json.dumps(manifest, indent=2, default=_json_default))

    pre_meta, pre_arrays = est.preprocessor_.get_state()
    (out / _PRE_JSON).write_text(json.dumps(pre_meta, indent=2, default=_json_default))
    np.savez(out / _PRE_NPZ, **pre_arrays)

    # Normalize to CPU tensors: XLA tensors must not be pickled raw, and
    # device-tagged archives (cuda:1, ...) are a portability hazard anyway.
    def _cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in module.state_dict().items()}

    state: dict[str, Any] = {"members": [_cpu_state(m) for m in members]}
    if weights is not None:  # without the rows of a retrieval model, which its member has
        state["snapshots"] = [
            {epoch: {k: v for k, v in _cpu_state(model).items()
                     if k not in getattr(model, "static_state_keys", ())}
             for epoch, model in models.items()}
            for models in est._snapshot_models
        ]
    elif len(members) == 1:
        state = state["members"][0]
    torch.save(state, out / _STATE)


def former_meaning(params: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
    """Rewrite ``params`` whose network had the weights ``state`` before 0.17 as those that
    build it now. Only for weights that do not fit: a registered model may use the same
    names for arguments and layers of its own."""
    if params.get("num_scaling") is False and any(
        key.endswith("front_scale.scale") for key in state
    ):
        params["num_scaling"] = True  # False did not stop this layer
    inner = params.get("backbone_params")
    if not inner or not isinstance(inner, dict):
        inner = params
    widths = [
        value.shape[1] for key, value in state.items()
        if re.fullmatch(r"(ev\.)?trunk\.\d+\.weight", key)
    ]
    if widths and inner.get("tower_hidden_sizes") is not None and not any(
        "towers." in key for key in state
    ):
        inner["tower_hidden_sizes"] = widths  # a single group of all columns ignored them


def load_model_dir(path: str, cls: type) -> Any:
    with preserve_rng(), single_precision():  # a new network draws weights
        return reading(path, lambda manifest, src: _load(manifest, src, path, cls))


def _load(manifest: dict[str, Any], src: Path, path: str, cls: type) -> Any:
    if manifest.get("library") != "masamlp":
        raise ValueError(f"{path} is not a masamlp model directory")
    if manifest["estimator"] != cls.__name__:
        raise ValueError(
            f"Model was saved as {manifest['estimator']}, not {cls.__name__}; "
            f"load it with {manifest['estimator']}.load_model"
        )

    params = manifest["params"]
    if isinstance(params.get("class_weight"), list):  # a dict in files from before 0.17
        params["class_weight"] = dict(params["class_weight"])
    if isinstance(params.get("numeric_scaler"), list):
        params["numeric_scaler"] = tuple(params["numeric_scaler"])
    est = cls(**params)
    fitted = manifest["fitted"]

    pre_meta = json.loads((src / _PRE_JSON).read_text())
    with np.load(src / _PRE_NPZ) as npz:
        pre_arrays = {k: npz[k] for k in npz.files}
    kind = FieldTokenizer if pre_meta.get("tokenizer") else TabularPreprocessor
    est.preprocessor_ = kind.from_state(pre_meta, pre_arrays)

    resolved_params = fitted.get("resolved_model_params", est.model_params)
    est.resolved_model_params_ = resolved_params
    n_members = fitted.get("n_members", 1)
    member_params = fitted.get("resolved_member_model_params", [resolved_params] * n_members)
    est.resolved_member_model_params_ = member_params
    state = torch.load(src / _STATE, weights_only=True, map_location="cpu")
    weights = fitted.get("snapshot_weights")
    states = [state] if n_members == 1 and weights is None else state["members"]

    def build(params: dict[str, Any] | None, state: dict[str, torch.Tensor]) -> torch.nn.Module:
        model = build_model(
            est.model,
            params,
            n_num=fitted["n_num"],
            cat_cardinalities=list(fitted["cat_cardinalities"]),
            out_dim=fitted["out_dim"],
            num_embedding=est.num_embedding,
        )
        if "candidate_shapes" in fitted:
            # Register placeholder buffers so load_state_dict can fill in the
            # retrieval corpus saved with the model.
            shapes = fitted["candidate_shapes"]
            model.set_candidates(
                torch.zeros(shapes["x_num"], dtype=torch.float32),
                torch.zeros(shapes["x_cat"], dtype=torch.int64),
                torch.zeros(shapes["y"], dtype=getattr(torch, shapes["y_dtype"])),
                torch.ones(shapes["y"][0]) if "cand_w" in state else None,
            )
        model.load_state_dict(state)
        return model

    est.models_ = []
    for member_state, params in zip(states, member_params, strict=True):
        if est.model == "tabm" and (params or {}).get("n_blocks") is None:
            # The automatic depth was another one before 0.17 for a table without numbers.
            blocks = {key.split(".")[1] for key in member_state if key.startswith("backbone.")}
            params = {**(params or {}), "n_blocks": len(blocks)}
        try:
            model = build(params, member_state)
        except RuntimeError:  # the weights do not fit: maybe a network from before 0.17
            former_meaning(params or {}, member_state)
            model = build(params, member_state)
        model.eval()
        est.models_.append(model)
    est.model_ = est.models_[0]
    est.snapshot_weights_ = est._snapshot_models = None
    if weights is not None:
        est.snapshot_weights_ = [dict(member) for member in weights]
        est._snapshot_models = [
            networks(model, states)
            for model, states in zip(est.models_, state["snapshots"], strict=True)
        ]

    est.dropped_params_ = manifest.get("dropped_params", [])
    est.batch_size_ = fitted.get("batch_size", est.batch_size)
    est.used_init_model_ = fitted.get("used_init_model", False)
    est.used_sample_weight_ = fitted.get("used_sample_weight", False)
    est.used_ple_bins_ = fitted.get("used_ple_bins", False)
    est.objective_ = None
    est.transform_name_ = fitted["transform_name"]
    est.out_dim_ = fitted["out_dim"]
    est.n_features_in_ = fitted["n_features_in"]
    est.feature_names_in_ = np.asarray(fitted["feature_names_in"], dtype=object)
    est.best_iteration_ = fitted["best_iteration"]
    est.best_score_ = fitted["best_score"]
    est.evals_result_ = fitted["evals_result"]
    est.best_iterations_ = fitted.get("best_iterations")
    est.best_scores_ = fitted.get("best_scores")
    est.diverged_at_ = fitted.get("diverged_at")
    est.member_evals_results_ = fitted.get("member_evals_results")
    if "classes" in fitted:
        est.classes_ = np.asarray(fitted["classes"], dtype=fitted.get("classes_dtype"))
    if hasattr(est, "target_standardize"):
        est.target_mean_ = est.target_std_ = None
        est.target_min_ = est.target_max_ = None
        if "target_mean" in fitted:
            est.target_mean_ = np.asarray(fitted["target_mean"], dtype=np.float64)
            est.target_std_ = np.asarray(fitted["target_std"], dtype=np.float64)
        if "target_min" in fitted:
            est.target_min_ = np.asarray(fitted["target_min"], dtype=np.float64)
            est.target_max_ = np.asarray(fitted["target_max"], dtype=np.float64)
    est._load_files(src)
    return est
