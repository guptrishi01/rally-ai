"""Learned models: which ones, which version, and loading them lazily.

Nothing here imports a machine-learning library at module import time.
`import tracking` - and the whole existing app - works on a machine with no
torch and no ultralytics; a missing backend is reported, as a
`BackendMissingError`, only at the moment that backend is asked for.

**Version pinning.** Every model the tracker can load is an entry in
`REGISTRY`: a `ModelSpec` naming the weights file, the release it belongs
to, its licence, and (once known) the SHA-256 of the file. A loaded model
comes back as a `LoadedModel` whose `source` string - e.g.
`"yolo11n@ultralytics-8.3.40"` - is what detections carry as their
provenance `source`, so a result can be traced to the exact model and
library that produced it.

**Weights are never in the repository.** They are downloaded to, and read
from, a per-user cache folder (`default_weights_dir`) or the folder
`ModelConfig.weights_dir` names. The file is always addressed by absolute
path, so the backend never drops a `.pt` in the working directory.

Licence note: Ultralytics YOLO is AGPL-3.0. That is acceptable here because
this project is open and non-commercial (spec section 12, decision 1); it
would not be for a closed distribution.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ModelConfig

logger = logging.getLogger(__name__)

__all__ = [
    "BALL_HEATMAP",
    "BALL_HEATMAP_V1",
    "BALL_HEATMAP_V2",
    "BALL_HEATMAP_V2_COMPAT",
    "BALL_HEATMAP_V2_FINE",
    "OnnxPeaks",
    "PERSON_YOLO",
    "POSE_YOLO",
    "REGISTRY",
    "STROKE_LOGREG",
    "STROKE_LOGREG_V2",
    "BackendMissingError",
    "LoadedModel",
    "TorchScriptHeatmap",
    "TwoStagePeaks",
    "ModelError",
    "ModelSpec",
    "WeightsChecksumError",
    "WeightsMissingError",
    "default_weights_dir",
    "import_backend",
    "load_ball_heatmap",
    "load_ball_peaks",
    "load_person_model",
    "load_pose_model",
    "model_spec",
    "stroke_model_path",
    "weights_checksum",
]


class ModelError(RuntimeError):
    """A learned model could not be provided."""


class BackendMissingError(ModelError):
    """The library a model needs is not installed."""


class WeightsMissingError(ModelError):
    """There are no trained weights for the model asked for."""


class WeightsChecksumError(ModelError):
    """A weights file is not the pinned one."""


@dataclass(frozen=True)
class ModelSpec:
    """One pinned model.

    Attributes:
        name: The registry key, e.g. "yolo11n".
        task: What it is for: "person", "pose" or "ball_heatmap".
        backend: The Python package that runs it.
        weights: The weights file's name, or None when none exist yet.
        release: The upstream release the weights belong to.
        licence: The licence the code and weights are under.
        sha256: The weights file's SHA-256, or None when not pinned.
        companion: The registry name of a second file loaded with this one
            (`ball-heatmap-v2`'s fine stage), each pinned by its own
            SHA-256; None for a single-file model.
    """

    name: str
    task: str
    backend: str
    weights: str | None
    release: str
    licence: str
    sha256: str | None = None
    companion: str | None = None


PERSON_YOLO = ModelSpec(
    name="yolo11n",
    task="person",
    backend="ultralytics",
    weights="yolo11n.pt",
    release="ultralytics assets v8.4.0",
    licence="AGPL-3.0",
    sha256="0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
)

BALL_HEATMAP = ModelSpec(
    name="ball-heatmap-v0",
    task="ball_heatmap",
    backend="torch",
    weights=None,
    release="untrained",
    licence="first-party",
)

BALL_HEATMAP_V1 = ModelSpec(
    name="ball-heatmap-v1",
    task="ball_heatmap",
    backend="torch",
    weights="ball-heatmap-v1.pt",
    release="first-party 2026-11-26 (Colab, one daylight match, tracker-made labels)",
    licence="first-party",
    sha256="c655cf6badfb03a388848c3c9cf073c8ac04985bed4ced2f19f5a6b3f71228a9",
)

# ball-heatmap-v2 (docs/ball-model-training.md, section 10): two ONNX fp32 files,
# a whole-picture "coarse" stage and a far-court "fine" stage, each pinned. Only
# the fp32 exports are registered: the int8-static exports found 0 of 785 held-out
# balls, and int8-dynamic matched fp32 but ran slower on the owner's laptop.
_V2_RELEASE = "first-party 2026-11-28 (Colab, one daylight match, tracker-made labels)"

BALL_HEATMAP_V2 = ModelSpec(
    name="ball-heatmap-v2",
    task="ball_peaks",
    backend="onnxruntime",
    weights="ball-heatmap-v2-coarse.onnx",
    release=_V2_RELEASE,
    licence="first-party",
    sha256="3ed82bc2642dc70b7280d299e040ec1bac622276973a251e7524f0fbb2840062",
    companion="ball-heatmap-v2-fine",
)

BALL_HEATMAP_V2_FINE = ModelSpec(
    name="ball-heatmap-v2-fine",
    task="ball_peaks_fine",
    backend="onnxruntime",
    weights="ball-heatmap-v2-fine.onnx",
    release=_V2_RELEASE,
    licence="first-party",
    sha256="532509e32618a4970f631d0a533c8a184f47fdf6cf095975b5c28e587c36f73a",
)

# The same v2 coarse network behind the v1 contract (three frames -> one heatmap,
# background = the median of the three), runnable by the existing v1 path.
BALL_HEATMAP_V2_COMPAT = ModelSpec(
    name="ball-heatmap-v2-compat",
    task="ball_heatmap",
    backend="torch",
    weights="ball-heatmap-v2-compat.pt",
    release=_V2_RELEASE + ", v1 contract",
    licence="first-party",
    sha256="58e1e78b7cd370a651fc7e7378f83863e48bd843bc2c45745b9dc985b47bf039",
)

POSE_YOLO = ModelSpec(
    name="yolo11n-pose",
    task="pose",
    backend="ultralytics",
    weights="yolo11n-pose.pt",
    release="ultralytics assets v8.4.0",
    licence="AGPL-3.0",
    sha256="869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
)

# stroke-logreg-v1 was trained on 2026-08-21, a TEST recording, before the split
# guard existed; it is retired as the default and stays loadable by name only.
STROKE_LOGREG = ModelSpec(
    name="stroke-logreg-v1",
    task="stroke",
    backend="numpy",
    weights="stroke-logreg-v1.json",
    release="trained on the owner's 2026-08-21 match, a test recording - retired as the "
    "default (scripts/train_stroke_model.py)",
    licence="first-party",
    sha256="3ae95859de244c6d5743fe838049c5d2d8c39c23283361cd1f95f2020b0b0347",
)

# The default: trained on 2026-08-18 part 1 only, the one train recording.
STROKE_LOGREG_V2 = ModelSpec(
    name="stroke-logreg-v2",
    task="stroke",
    backend="numpy",
    weights="stroke-logreg-v2.json",
    release="trained 2026-12-11 on 2026-08-18 part 1, the train recording "
    "(scripts/train_stroke_model.py)",
    licence="first-party",
    sha256="77dcc4e45769cc0851c9ecd41fb22b0a2d139456c6a344ff01bf2a55556b9e80",
)

REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        PERSON_YOLO,
        BALL_HEATMAP,
        BALL_HEATMAP_V1,
        BALL_HEATMAP_V2,
        BALL_HEATMAP_V2_FINE,
        BALL_HEATMAP_V2_COMPAT,
        POSE_YOLO,
        STROKE_LOGREG,
        STROKE_LOGREG_V2,
    )
}


@dataclass(frozen=True)
class LoadedModel:
    """A model ready to run, with where it came from.

    Attributes:
        spec: The pinned entry it was loaded from.
        model: The backend's own model object.
        source: "name@backend-version", for provenance.
        weights_path: The file it was loaded from.
    """

    spec: ModelSpec
    model: Any
    source: str
    weights_path: Path | None


def model_spec(name: str) -> ModelSpec:
    """Looks a model up in the registry.

    Args:
        name: The registry key.

    Returns:
        Its pinned entry.

    Raises:
        ModelError: If no such model is registered.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise ModelError(f"Unknown model {name!r}; registered: {known}.") from None


def default_weights_dir() -> Path:
    """Names the per-user folder weights are kept in, outside any repository.

    Returns:
        `%LOCALAPPDATA%/rally-ai/models` on Windows, otherwise
        `$XDG_CACHE_HOME/rally-ai/models` or `~/.cache/rally-ai/models`.
        Not created here.
    """
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"])
    elif os.environ.get("XDG_CACHE_HOME"):
        base = Path(os.environ["XDG_CACHE_HOME"])
    else:
        base = Path.home() / ".cache"
    return base / "rally-ai" / "models"


def import_backend(name: str) -> Any:
    """Imports a model backend at the moment it is needed.

    Args:
        name: The package, e.g. "ultralytics".

    Returns:
        The imported module.

    Raises:
        BackendMissingError: If it is not installed (or fails to import),
            saying how to install it.
    """
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise BackendMissingError(
            f"The {name!r} package is needed for this model but could not be imported "
            f"({error}). Install it with `pip install -r requirements.txt`, or use the "
            "classic detector, which needs no learned model."
        ) from error


def weights_checksum(path: Path | str) -> str:
    """Hashes a weights file.

    Args:
        path: The file.

    Returns:
        Its SHA-256 as lowercase hex.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_person_model(config: ModelConfig | None = None) -> LoadedModel:
    """Loads the pinned person detector, downloading its weights if absent.

    The weights live in `config.weights_dir` (default: the per-user cache
    folder), addressed by absolute path so nothing lands in the working
    directory.

    Args:
        config: Which model, where its weights are kept, and whether the
            file's checksum is enforced.

    Returns:
        The loaded model with its provenance string.

    Raises:
        ModelError: If the configured model is not a person detector.
        BackendMissingError: If ultralytics (or torch under it) is not
            installed.
        WeightsChecksumError: If the weights file is not the pinned one.
    """
    config = config or ModelConfig()
    spec = model_spec(config.person_model)
    if spec.task != "person" or spec.weights is None:
        raise ModelError(f"{spec.name!r} is not a person detector.")
    return _load_yolo(spec, config)


def load_pose_model(config: ModelConfig | None = None) -> LoadedModel:
    """Loads the pinned pose model, downloading its weights if absent.

    Same rules as `load_person_model`: per-user folder, absolute path,
    checksum enforced.

    Args:
        config: Which model, where its weights are kept, and whether the
            file's checksum is enforced.

    Returns:
        The loaded model with its provenance string.

    Raises:
        ModelError: If the configured model is not a pose model.
        BackendMissingError: If ultralytics (or torch under it) is not
            installed.
        WeightsChecksumError: If the weights file is not the pinned one.
    """
    config = config or ModelConfig()
    spec = model_spec(config.pose_model)
    if spec.task != "pose" or spec.weights is None:
        raise ModelError(f"{spec.name!r} is not a pose model.")
    return _load_yolo(spec, config)


def _opencv_threads() -> tuple[Any, int]:
    """OpenCV and its current thread count, read before a backend import."""
    import cv2

    return cv2, int(cv2.getNumThreads())


def _restore_opencv_threads(cv2: Any, before: int) -> None:
    """Sets OpenCV's thread count back to what it was before ultralytics loaded.

    Importing `ultralytics` (8.4.x: `ultralytics/utils/__init__.py`) calls
    `cv2.setNumThreads(0)` for its training data loaders, which left every
    OpenCV call in the tracker single-threaded. Restoring the count changes
    no result (measured byte-identical, 2026-12-03 speed lab, step 2) and
    is not part of any provenance name or checkpoint fingerprint.

    Args:
        cv2: The OpenCV module.
        before: The thread count read before the import.
    """
    after = int(cv2.getNumThreads())
    if after != before:
        cv2.setNumThreads(before)
        logger.debug("Restored OpenCV threads to %d (the backend import set %d)", before, after)


def limit_torch_threads(threads: int) -> None:
    """Caps the CPU threads torch may use in this process.

    The player and pose models (ultralytics, on torch) otherwise take every
    core, and compete for them with the ball model's onnxruntime threads
    and the video decoder. The cap is process-wide, so it is set once,
    before any model runs. It is a speed setting only: it is not part of
    any provenance name or checkpoint fingerprint.

    Args:
        threads: The most threads torch may use; at least 1.

    Raises:
        ValueError: If `threads` is below 1.
        BackendMissingError: If torch is not installed.
    """
    if int(threads) < 1:
        raise ValueError("torch needs at least one thread.")
    torch = import_backend("torch")
    torch.set_num_threads(int(threads))
    logger.info("torch limited to %d CPU thread(s)", int(threads))


def _load_yolo(spec: ModelSpec, config: ModelConfig) -> LoadedModel:
    """Loads one pinned Ultralytics model from the weights folder."""
    cv2, threads_before = _opencv_threads()
    try:
        backend = import_backend(spec.backend)
        folder = Path(config.weights_dir) if config.weights_dir else default_weights_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = (folder / spec.weights).resolve()
        check = config.verify_checksum and spec.sha256 is not None
        present = path.is_file()
        if check and present:
            _verify(path, spec)
        # Given an absolute path that does not exist yet, the backend downloads
        # the pinned asset to exactly that path - never the working directory.
        model = backend.YOLO(str(path))
    finally:
        _restore_opencv_threads(cv2, threads_before)
    if check and not present and path.is_file():
        _verify(path, spec)
    version = getattr(backend, "__version__", "unknown")
    source = f"{spec.name}@{spec.backend}-{version}"
    logger.info("Loaded %s model %s from %s", spec.task, source, path)
    return LoadedModel(spec=spec, model=model, source=source, weights_path=path)


def _verify(path: Path, spec: ModelSpec) -> None:
    """Raises `WeightsChecksumError` unless the file is the pinned one."""
    found = weights_checksum(path)
    if found != spec.sha256:
        # Only the Ultralytics models are fetched by their backend; every
        # other pinned file is copied in by hand and never downloaded.
        fix = (
            "Delete the file to download it again"
            if spec.backend == "ultralytics"
            else "The file is damaged or another version: copy the pinned file there again "
            "(it is never downloaded automatically)"
        )
        raise WeightsChecksumError(
            f"{path.name}: checksum {found[:12]}... is not the pinned "
            f"{str(spec.sha256)[:12]}... for {spec.name} ({spec.release}). {fix}, or turn "
            "off ModelConfig.verify_checksum."
        )


class TorchScriptHeatmap:
    """Adapts an exported TorchScript ball model to `ball.HeatmapModel`.

    The exported module takes the three frames exactly as the tracker
    holds them - a (3, H, W, 3) uint8 tensor - and returns an (H, W)
    heatmap in 0..1. Resizing and normalising live *inside* the exported
    module (docs/ball-model-training.md), so they are pinned by the same
    SHA-256 as the weights and cannot drift from what was trained.

    Attributes:
        module: The loaded TorchScript module.
    """

    def __init__(self, module: Any, torch: Any) -> None:
        """Wraps a loaded module.

        Args:
            module: The TorchScript module, in eval mode.
            torch: The torch package.
        """
        self.module = module
        self._torch = torch

    def predict(self, frames: Any) -> Any:
        """Scores every pixel of the middle frame.

        Args:
            frames: (3, H, W, 3) uint8 RGB: earlier, judged, later.

        Returns:
            (H, W) float heatmap.
        """
        import numpy as np

        with self._torch.no_grad():
            heat = self.module(self._torch.from_numpy(np.ascontiguousarray(frames)))
        return np.asarray(heat.detach().cpu().numpy(), dtype=float)

    @property
    def can_crop(self) -> bool:
        """True when the module exposes its network, so a region can be run alone."""
        return hasattr(self.module, "net")

    def predict_region(self, frames: Any) -> Any:
        """Scores a region of frames that are already at the model's own scale.

        The exported wrapper always resizes to its fixed input size, so a
        crop cannot go through it. This feeds the wrapper's own network
        with the wrapper's own normalisation (uint8 RGB / 255, the three
        frames' channels stacked in order) - `check_region_path` confirms
        on load that the two agree on the full-size input.

        Args:
            frames: (3, h, w, 3) uint8 RGB, h and w multiples of 8.

        Returns:
            (h, w) float heatmap in 0..1.
        """
        import numpy as np

        torch = self._torch
        tensor = torch.from_numpy(np.ascontiguousarray(frames))
        count, height, width = tensor.shape[0], tensor.shape[1], tensor.shape[2]
        with torch.no_grad():
            planes = tensor.permute(0, 3, 1, 2).float() / 255.0
            heat = torch.sigmoid(self.module.net(planes.reshape(1, 3 * count, height, width)))
        return np.asarray(heat[0, 0].detach().cpu().numpy(), dtype=float)

    def check_region_path(self, input_size: tuple[int, int]) -> float:
        """Measures how far `predict_region` is from the pinned wrapper.

        Args:
            input_size: (width, height) the wrapper resizes to.

        Returns:
            The largest absolute heatmap difference on a fixed random input
            already at that size (where the wrapper's resize is the
            identity).
        """
        import numpy as np

        width, height = input_size
        frames = np.random.default_rng(0).integers(0, 256, (3, height, width, 3), np.uint8)
        return float(np.abs(self.predict(frames) - self.predict_region(frames)).max())


def load_ball_heatmap(
    config: ModelConfig | None = None,
    threads: int | None = None,
    input_size: tuple[int, int] = (512, 288),
) -> LoadedModel:
    """Loads the learned ball detector (Track B) from pinned, local weights.

    Weights are never downloaded and never committed: a trained file is
    copied into the weights folder by hand, and its registry entry must
    name the file and pin its SHA-256 (docs/ball-model-training.md, "Pin
    the weights"). Until then this raises.

    Args:
        config: Which ball model (`ModelConfig.ball_model`), where weights
            are kept, and whether the checksum is enforced.
        threads: CPU threads for torch, or None to leave its default.
        input_size: (width, height) the model was trained at; used to
            check, on load, that a region run through the module's network
            matches the pinned wrapper (`TorchScriptHeatmap.check_region_path`).

    Returns:
        The loaded model, wrapped as a `ball.HeatmapModel`, with its
        provenance string ("name@release").

    Raises:
        ModelError: If the configured entry is not a ball model.
        WeightsMissingError: If the entry names no trained weights, or the
            file is not in the weights folder.
        WeightsChecksumError: If the file is not the pinned one, or the
            entry pins no checksum while checksums are enforced.
        BackendMissingError: If torch is not installed.
        ModelError: Also when the module's network, run on a region, does
            not reproduce the wrapper.
    """
    config = config or ModelConfig()
    spec = model_spec(config.ball_model)
    if spec.task == "ball_peaks":
        raise ModelError(
            f"{spec.name!r} uses the two-stage v2 contract; load it with load_ball_peaks."
        )
    if spec.task != "ball_heatmap":
        raise ModelError(f"{spec.name!r} is not a ball model.")
    path = _pinned_file(spec, config)
    torch = import_backend(spec.backend)
    if threads:
        torch.set_num_threads(int(threads))
    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()
    wrapped = TorchScriptHeatmap(module, torch)
    if wrapped.can_crop:
        drift = wrapped.check_region_path(input_size)
        if drift > 1e-4:
            raise ModelError(
                f"{spec.name!r}: running a region through its network differs from the pinned "
                f"wrapper by {drift:.2g}; region crops cannot be trusted with this export."
            )
    source = f"{spec.name}@{spec.release}"
    logger.info("Loaded ball model %s from %s", source, path)
    return LoadedModel(spec=spec, model=wrapped, source=source, weights_path=path)


def _pinned_file(spec: ModelSpec, config: ModelConfig) -> Path:
    """Finds a ball model's local weights file and verifies its checksum.

    Args:
        spec: The registry entry.
        config: Where weights are kept and whether checksums are enforced.

    Returns:
        The file's absolute path.

    Raises:
        WeightsMissingError: If the entry names no trained weights, or the
            file is not in the weights folder.
        WeightsChecksumError: If the file is not the pinned one, or the
            entry pins no checksum while checksums are enforced.
    """
    if spec.weights is None:
        raise WeightsMissingError(
            f"No trained weights exist for {spec.name!r}. The learned ball detector (Track B) "
            "has not been trained; use the classic `ball.MotionBallDetector`."
        )
    folder = Path(config.weights_dir) if config.weights_dir else default_weights_dir()
    path = (folder / spec.weights).resolve()
    if not path.is_file():
        raise WeightsMissingError(
            f"{spec.name!r} expects its trained weights at {path}; copy the exported file there "
            "(weights are never downloaded automatically and never committed)."
        )
    if config.verify_checksum:
        if spec.sha256 is None:
            raise WeightsChecksumError(
                f"{spec.name!r} pins no SHA-256, so {path.name} cannot be verified. Add its "
                "checksum (tracking.models.weights_checksum) to the registry entry."
            )
        _verify(path, spec)
    return path


class OnnxPeaks:
    """Adapts one exported v2 stage (an onnxruntime session) to `ball.PeakModel`.

    The exported graph takes `frames` (3, H, W, 3) uint8 RGB and
    `background` (H, W, 3) uint8 RGB, and returns `peaks` (3, 4, 3): for
    each of the three frames, its four best local maxima as (x, y, score)
    in the input's own pixels. The peak finder is inside the pinned file;
    no resizing is - the caller reduces frames with area averaging.

    Attributes:
        session: The onnxruntime inference session.
    """

    def __init__(self, session: Any) -> None:
        """Wraps a session.

        Args:
            session: An `onnxruntime.InferenceSession` (or a stand-in with
                `run` and `get_inputs`).

        Raises:
            ModelError: If its inputs are not `frames` and `background`.
        """
        names = sorted(node.name for node in session.get_inputs())
        if names != ["background", "frames"]:
            raise ModelError(
                f"A v2 ball stage must take 'frames' and 'background'; this one takes {names}."
            )
        self.session = session

    def peaks(self, frames: Any, background: Any) -> Any:
        """Finds the ball candidates in three consecutive frames.

        Args:
            frames: (3, H, W, 3) uint8 RGB, in play order.
            background: (H, W, 3) uint8 RGB, the same size.

        Returns:
            (3, k, 3) float array of (x, y, score), best first per frame.

        Raises:
            ModelError: If the output is not (3, k, 3).
        """
        import numpy as np

        feed = {
            "frames": np.ascontiguousarray(frames, dtype=np.uint8),
            "background": np.ascontiguousarray(background, dtype=np.uint8),
        }
        found = np.asarray(self.session.run(["peaks"], feed)[0], dtype=float)
        if found.ndim != 3 or found.shape[0] != 3 or found.shape[2] != 3:
            raise ModelError(f"A v2 ball stage returned peaks of shape {found.shape}.")
        return found


@dataclass(frozen=True)
class TwoStagePeaks:
    """The two stages of `ball-heatmap-v2`, loaded together.

    Attributes:
        coarse: The whole-picture stage (288x512 input).
        fine: The far-court stage (a crop at `HeatmapConfig.fine_scale`).
    """

    coarse: Any
    fine: Any


# Environment variables that choose where and how the v2 ball model runs (a
# GPU on a cluster, spinning threads) without changing any tracker setting,
# provenance name or checkpoint fingerprint.
ORT_PROVIDERS_ENV = "RALLYAI_ORT_PROVIDERS"
ORT_NO_SPIN_ENV = "RALLYAI_ORT_NO_SPIN"


def ort_threads_spin() -> bool:
    """Whether onnxruntime's worker threads spin between calls (v2 ball model).

    They sleep by default: measured in the 2026-12-03 speed lab (step 1) as
    11-14% faster on the clock and about half the CPU, with byte-identical
    candidates. `RALLYAI_ORT_NO_SPIN=0` turns spinning back on; unset, empty
    or any other value (the old opt-in `RALLYAI_ORT_NO_SPIN=1` included)
    keeps the threads sleeping.

    Returns:
        True only when `RALLYAI_ORT_NO_SPIN` is "0".
    """
    return os.environ.get(ORT_NO_SPIN_ENV, "").strip() == "0"


def _check_providers_used(session: Any, asked: list[str], path: Path) -> list[str]:
    """Refuses a session that silently left a provider it was asked to use.

    onnxruntime falls back to the CPU without an error when a listed GPU
    provider cannot start (seen on a cluster where the CUDA 13 / cuDNN 9
    libraries were not on the library search path), so being *available*
    is not enough - the session itself is asked what it runs on.

    Args:
        session: The created onnxruntime session.
        asked: The providers asked for through `RALLYAI_ORT_PROVIDERS`,
            the CPU left out.
        path: The model file the session was opened on, for the message.

    Returns:
        The providers the session actually uses.

    Raises:
        ModelError: If any provider asked for is not among them.
    """
    getter = getattr(session, "get_providers", None)
    used = [str(name) for name in getter()] if callable(getter) else []
    missing = [name for name in asked if name not in used]
    if missing:
        raise ModelError(
            f"{ORT_PROVIDERS_ENV} asked for {', '.join(missing)}, but onnxruntime opened "
            f"{path.name} on {', '.join(used) or 'no reported provider'} instead. onnxruntime "
            "drops a GPU provider silently when it cannot start it - most likely the CUDA "
            "and cuDNN libraries this onnxruntime-gpu build needs were not found on the "
            "library search path (LD_LIBRARY_PATH on Linux, PATH on Windows). Load them "
            f"(e.g. `module load` CUDA and cuDNN), or unset {ORT_PROVIDERS_ENV} to run on "
            "the CPU."
        )
    return used


def onnx_providers(runtime) -> list[str]:
    """The onnxruntime execution providers the v2 ball model is opened on.

    `RALLYAI_ORT_PROVIDERS` (comma-separated, e.g.
    "CUDAExecutionProvider") picks them; unset means the CPU only, as
    before. The CPU is always kept last as the fallback for any operator
    the others do not run. A provider asked for but missing from this
    onnxruntime build is an error, never a silent switch to the CPU. The
    provider is not part of the checkpoint fingerprint: a GPU computes in a
    slightly different order, so candidates may differ by tiny amounts, and
    each chunk's timing file records the providers actually used.

    Args:
        runtime: The imported onnxruntime module.

    Returns:
        Provider names, most preferred first.

    Raises:
        BackendMissingError: If a provider asked for is not available.
    """
    raw = os.environ.get(ORT_PROVIDERS_ENV, "")
    wanted = [name.strip() for name in raw.split(",") if name.strip()]
    if not wanted:
        return ["CPUExecutionProvider"]
    available = getattr(runtime, "get_available_providers", None)
    if available is not None:
        have = set(available())
        missing = [name for name in wanted if name not in have]
        if missing:
            raise BackendMissingError(
                f"{ORT_PROVIDERS_ENV} asks for {', '.join(missing)}, which this onnxruntime "
                f"build does not have (it has {', '.join(sorted(have))}). Install "
                "onnxruntime-gpu with a matching CUDA, or unset the variable for the CPU."
            )
    if "CPUExecutionProvider" not in wanted:
        wanted.append("CPUExecutionProvider")
    return wanted


def load_ball_peaks(config: ModelConfig | None = None, threads: int | None = None) -> LoadedModel:
    """Loads a two-stage v2 ball model (`ball-heatmap-v2`) from pinned, local files.

    Both files must be in the weights folder and match their own pinned
    SHA-256 before onnxruntime is even imported. Never downloaded, never
    committed - the same rules as `load_ball_heatmap`.

    Args:
        config: Which ball model (`ModelConfig.ball_model`), where weights
            are kept, and whether checksums are enforced.
        threads: CPU threads for onnxruntime (`intra_op_num_threads`), or
            None to leave its default.

    Returns:
        The loaded model, a `TwoStagePeaks` of `OnnxPeaks`, with its
        provenance string ("name@release").

    Raises:
        ModelError: If the configured entry is not a two-stage ball model,
            or a session silently left a GPU provider asked for through
            `RALLYAI_ORT_PROVIDERS` (it would otherwise run on the CPU).
        WeightsMissingError: If either file is not in the weights folder.
        WeightsChecksumError: If either file is not the pinned one.
        BackendMissingError: If onnxruntime is not installed.
    """
    config = config or ModelConfig()
    spec = model_spec(config.ball_model)
    if spec.task != "ball_peaks" or spec.companion is None:
        raise ModelError(f"{spec.name!r} is not a two-stage (v2) ball model.")
    fine_spec = model_spec(spec.companion)
    coarse_path = _pinned_file(spec, config)
    fine_path = _pinned_file(fine_spec, config)
    runtime = import_backend(spec.backend)
    options = runtime.SessionOptions()
    options.graph_optimization_level = runtime.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = int(threads)
    if not ort_threads_spin():
        # Worker threads sleep instead of spinning between calls (the default;
        # `RALLYAI_ORT_NO_SPIN=0` spins). Same output, less time and CPU.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = onnx_providers(runtime)
    asked = [name for name in providers if name != "CPUExecutionProvider"]
    used: list[str] = []

    def session(path: Path) -> OnnxPeaks:
        """Opens one stage on the providers asked for (the CPU by default)."""
        made = runtime.InferenceSession(str(path), options, providers=providers)
        for name in _check_providers_used(made, asked, path):
            if name not in used:
                used.append(name)
        return OnnxPeaks(made)

    model = TwoStagePeaks(coarse=session(coarse_path), fine=session(fine_path))
    version = getattr(runtime, "__version__", "unknown")
    source = f"{spec.name}@{spec.release}"
    logger.info(
        "Loaded ball model %s (onnxruntime %s, providers %s) from %s and %s",
        source,
        version,
        ",".join(used) or "unreported",
        coarse_path,
        fine_path.name,
    )
    return LoadedModel(spec=spec, model=model, source=source, weights_path=coarse_path)


def stroke_model_path(name: str, config: ModelConfig | None = None) -> Path:
    """Finds and verifies the learned stroke model's file (`tracking.stroke_model`).

    The file is a small JSON of logistic-regression weights, read with
    numpy alone - no backend is imported. Like the ball model it is never
    downloaded and never committed: `scripts/train_stroke_model.py` writes
    it to the weights folder and prints the SHA-256 its registry entry
    must pin.

    Args:
        name: The registry entry, e.g. "stroke-logreg-v1".
        config: Where weights are kept and whether checksums are enforced.

    Returns:
        The verified file's absolute path.

    Raises:
        ModelError: If the entry is not a stroke model.
        WeightsMissingError: If the file is not in the weights folder.
        WeightsChecksumError: If it is not the pinned file, or the entry
            pins no checksum while checksums are enforced.
    """
    config = config or ModelConfig()
    spec = model_spec(name)
    if spec.task != "stroke" or spec.weights is None:
        raise ModelError(f"{spec.name!r} is not a stroke model.")
    folder = Path(config.weights_dir) if config.weights_dir else default_weights_dir()
    path = (folder / spec.weights).resolve()
    if not path.is_file():
        raise WeightsMissingError(
            f"{spec.name!r} expects its trained file at {path}; train it with "
            "scripts/train_stroke_model.py, or use --stroke-classifier rules."
        )
    if config.verify_checksum:
        if spec.sha256 is None:
            raise WeightsChecksumError(
                f"{spec.name!r} pins no SHA-256, so {path.name} cannot be verified. Add the "
                "checksum scripts/train_stroke_model.py printed to its registry entry."
            )
        _verify(path, spec)
    return path
