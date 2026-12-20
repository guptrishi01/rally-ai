"""Tests for lazy, version-pinned model loading. No real backend is touched."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import pytest

from tracking import models, timing
from tracking.config import ModelConfig


@pytest.fixture(autouse=True)
def _no_onnxruntime_environment(monkeypatch):
    """Keeps every test independent of the caller's onnxruntime variables.

    `RALLYAI_ORT_PROVIDERS` and `RALLYAI_ORT_NO_SPIN` change how the v2 ball
    model is opened; a test that needs one sets it itself.
    """
    monkeypatch.delenv(models.ORT_PROVIDERS_ENV, raising=False)
    monkeypatch.delenv(models.ORT_NO_SPIN_ENV, raising=False)


def _fake_backend(created: list, payload: bytes | None = None):
    """Builds a stand-in for the ultralytics module.

    Its `YOLO` records the path it was given and, like the real one,
    "downloads" the weights to that path when they are missing.
    """

    class FakeYolo:
        def __init__(self, path):
            created.append(path)
            if payload is not None and not Path(path).is_file():
                Path(path).write_bytes(payload)

    return types.SimpleNamespace(YOLO=FakeYolo, __version__="9.9.9")


def _register(monkeypatch, payload: bytes) -> ModelConfig:
    """Registers a fake person model pinned to `payload`'s checksum."""
    spec = models.ModelSpec(
        name="fake-person",
        task="person",
        backend="fake_backend",
        weights="fake.pt",
        release="test",
        licence="none",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(models.REGISTRY, spec.name, spec)
    return ModelConfig(person_model=spec.name)


def test_importing_the_tracker_loads_no_ml_library():
    import tracking  # noqa: F401
    import tracking.ball  # noqa: F401
    import tracking.players  # noqa: F401

    assert "torch" not in sys.modules
    assert "ultralytics" not in sys.modules
    assert "onnxruntime" not in sys.modules


def test_the_registry_pins_the_person_model_and_its_licence():
    spec = models.model_spec("yolo11n")

    assert spec is models.PERSON_YOLO
    assert spec.weights == "yolo11n.pt"
    assert spec.licence == "AGPL-3.0"
    assert len(spec.sha256) == 64


def test_an_unknown_model_name_lists_the_known_ones():
    with pytest.raises(models.ModelError, match="yolo11n"):
        models.model_spec("yolo99")


def test_a_missing_backend_is_a_typed_error_with_install_advice():
    with pytest.raises(models.BackendMissingError, match="pip install"):
        models.import_backend("a_backend_that_is_not_installed")


def test_requesting_yolo_without_ultralytics_raises_only_then(monkeypatch, tmp_path):
    # None in sys.modules makes `import ultralytics` raise ImportError.
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    with pytest.raises(models.BackendMissingError, match="ultralytics"):
        models.load_person_model(ModelConfig(weights_dir=tmp_path))


@pytest.mark.parametrize(
    ("platform", "environment", "expected"),
    [
        ("win32", {"LOCALAPPDATA": "C:/Local"}, Path("C:/Local/rally-ai/models")),
        ("linux", {"XDG_CACHE_HOME": "/xdg"}, Path("/xdg/rally-ai/models")),
        ("linux", {}, Path.home() / ".cache" / "rally-ai" / "models"),
    ],
)
def test_weights_default_to_a_per_user_folder(monkeypatch, platform, environment, expected):
    monkeypatch.setattr(sys, "platform", platform)
    for name in ("LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert models.default_weights_dir() == expected


def test_the_default_folder_is_outside_the_repository():
    repo = Path(__file__).resolve().parents[2]

    assert repo not in models.default_weights_dir().resolve().parents


@pytest.fixture
def opencv_threads():
    """OpenCV's thread count, set to a known value and put back afterwards."""
    import cv2

    before = cv2.getNumThreads()
    cv2.setNumThreads(3)
    yield cv2
    cv2.setNumThreads(before)


def _backend_that_resets_opencv(created: list, cv2):
    """A stand-in for ultralytics, whose import calls `cv2.setNumThreads(0)`."""
    cv2.setNumThreads(0)
    return _fake_backend(created, b"weights")


def test_opencv_threads_are_restored_after_the_backend_import(
    monkeypatch, tmp_path, opencv_threads
):
    created: list = []
    config = _register(monkeypatch, b"weights")
    monkeypatch.setattr(
        models, "import_backend", lambda name: _backend_that_resets_opencv(created, opencv_threads)
    )

    config = ModelConfig(person_model=config.person_model, weights_dir=tmp_path)

    loaded = models.load_person_model(config)

    assert opencv_threads.getNumThreads() == 3
    # Nothing about threads reaches the provenance name the fingerprint uses.
    assert loaded.source == "fake-person@fake_backend-9.9.9"


def test_opencv_threads_are_restored_even_when_loading_fails(
    monkeypatch, tmp_path, opencv_threads
):
    def broken(name):
        opencv_threads.setNumThreads(0)
        raise models.BackendMissingError("no backend")

    monkeypatch.setattr(models, "import_backend", broken)

    with pytest.raises(models.BackendMissingError):
        models.load_person_model(ModelConfig(weights_dir=tmp_path))
    assert opencv_threads.getNumThreads() == 3


def test_opencv_threads_left_alone_are_not_touched(monkeypatch, tmp_path, opencv_threads):
    calls: list = []
    real_set = opencv_threads.setNumThreads
    monkeypatch.setattr(opencv_threads, "setNumThreads", lambda n: calls.append(n) or real_set(n))
    config = _register(monkeypatch, b"weights")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend([], b"weights"))

    models.load_person_model(ModelConfig(person_model=config.person_model, weights_dir=tmp_path))

    assert calls == [] and opencv_threads.getNumThreads() == 3


def test_loading_downloads_to_an_absolute_path_and_names_the_version(monkeypatch, tmp_path):
    created: list = []
    config = _register(monkeypatch, b"weights")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend(created, b"weights"))
    monkeypatch.setattr(models, "default_weights_dir", lambda: tmp_path / "cache")

    loaded = models.load_person_model(config)

    assert Path(created[0]).is_absolute()
    assert Path(created[0]) == (tmp_path / "cache" / "fake.pt").resolve()
    assert loaded.source == "fake-person@fake_backend-9.9.9"
    assert loaded.weights_path == Path(created[0])
    assert loaded.spec.name == "fake-person"


def test_a_downloaded_file_that_is_not_the_pinned_one_is_refused(monkeypatch, tmp_path):
    config = _register(monkeypatch, b"weights")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend([], b"tampered"))

    with pytest.raises(models.WeightsChecksumError, match="fake.pt"):
        models.load_person_model(
            ModelConfig(person_model=config.person_model, weights_dir=tmp_path)
        )


def test_an_existing_wrong_file_is_refused_before_it_is_ever_loaded(monkeypatch, tmp_path):
    created: list = []
    config = _register(monkeypatch, b"weights")
    (tmp_path / "fake.pt").write_bytes(b"something else")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend(created))

    with pytest.raises(models.WeightsChecksumError):
        models.load_person_model(
            ModelConfig(person_model=config.person_model, weights_dir=tmp_path)
        )
    assert created == []


def test_an_existing_pinned_file_loads(monkeypatch, tmp_path):
    created: list = []
    config = _register(monkeypatch, b"weights")
    (tmp_path / "fake.pt").write_bytes(b"weights")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend(created))

    loaded = models.load_person_model(
        ModelConfig(person_model=config.person_model, weights_dir=tmp_path)
    )

    assert len(created) == 1
    assert loaded.model is not None


def test_checksum_enforcement_can_be_turned_off(monkeypatch, tmp_path):
    config = _register(monkeypatch, b"weights")
    monkeypatch.setattr(models, "import_backend", lambda name: _fake_backend([], b"tampered"))

    loaded = models.load_person_model(
        ModelConfig(
            person_model=config.person_model, weights_dir=tmp_path, verify_checksum=False
        )
    )

    assert loaded.weights_path.read_bytes() == b"tampered"


def test_a_model_that_is_not_a_person_detector_is_refused(tmp_path):
    with pytest.raises(models.ModelError, match="not a person detector"):
        models.load_person_model(
            ModelConfig(person_model="ball-heatmap-v0", weights_dir=tmp_path)
        )


def test_the_learned_ball_model_says_it_has_no_trained_weights():
    with pytest.raises(models.WeightsMissingError, match="No trained weights"):
        models.load_ball_heatmap()
    assert models.BALL_HEATMAP.weights is None


def test_weights_checksum_is_sha256(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"abc")

    assert models.weights_checksum(path) == hashlib.sha256(b"abc").hexdigest()


class _FakeTensor:
    """Just enough of a torch tensor for the adapter."""

    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def _fake_torch(loaded: list):
    """A stand-in for torch: `jit.load` records its path; the module halves the middle frame."""

    class Module:
        def __init__(self):
            self.evaluated = False

        def eval(self):
            self.evaluated = True

        def __call__(self, tensor):
            return _FakeTensor(tensor.array[1, :, :, 0] / 510.0)

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def load(path, map_location=None):
        loaded.append((path, map_location))
        module = Module()
        loaded.append(module)
        return module

    return types.SimpleNamespace(
        jit=types.SimpleNamespace(load=load),
        no_grad=NoGrad,
        from_numpy=_FakeTensor,
    )


def _ball_spec(monkeypatch, payload: bytes, *, sha=True, weights="ball.pt", task="ball_heatmap"):
    """Registers a trained-looking ball model and returns its config's name."""
    spec = models.ModelSpec(
        name="ball-test",
        task=task,
        backend="torch",
        weights=weights,
        release="first-party 2026-12-01",
        licence="first-party",
        sha256=hashlib.sha256(payload).hexdigest() if sha else None,
    )
    monkeypatch.setitem(models.REGISTRY, spec.name, spec)
    return spec.name


def test_a_pinned_trained_ball_model_loads_on_cpu_and_predicts(monkeypatch, tmp_path):
    import numpy as np

    name = _ball_spec(monkeypatch, b"scripted")
    (tmp_path / "ball.pt").write_bytes(b"scripted")
    loaded = []
    monkeypatch.setattr(models, "import_backend", lambda backend: _fake_torch(loaded))
    model = models.load_ball_heatmap(ModelConfig(ball_model=name, weights_dir=tmp_path))
    assert model.source == "ball-test@first-party 2026-12-01"
    assert loaded[0] == (str((tmp_path / "ball.pt").resolve()), "cpu") and loaded[1].evaluated
    frames = np.full((3, 4, 5, 3), 255, dtype=np.uint8)
    heat = model.model.predict(frames)
    assert heat.shape == (4, 5) and np.allclose(heat, 0.5)


def test_a_ball_model_file_that_is_missing_or_not_pinned_is_refused(monkeypatch, tmp_path):
    name = _ball_spec(monkeypatch, b"scripted")
    config = ModelConfig(ball_model=name, weights_dir=tmp_path)
    with pytest.raises(models.WeightsMissingError, match="copy the exported file there"):
        models.load_ball_heatmap(config)
    (tmp_path / "ball.pt").write_bytes(b"tampered")
    with pytest.raises(models.WeightsChecksumError):
        models.load_ball_heatmap(config)
    name = _ball_spec(monkeypatch, b"tampered", sha=False)
    with pytest.raises(models.WeightsChecksumError, match="pins no SHA-256"):
        models.load_ball_heatmap(config)
    loaded = []
    monkeypatch.setattr(models, "import_backend", lambda backend: _fake_torch(loaded))
    unchecked = ModelConfig(ball_model=name, weights_dir=tmp_path, verify_checksum=False)
    assert models.load_ball_heatmap(unchecked).weights_path.name == "ball.pt"


def test_a_ball_model_entry_must_be_a_ball_model(monkeypatch, tmp_path):
    with pytest.raises(models.ModelError, match="is not a ball model"):
        models.load_ball_heatmap(ModelConfig(ball_model="yolo11n", weights_dir=tmp_path))


def test_ball_weights_are_looked_for_in_the_per_user_folder_by_default(monkeypatch, tmp_path):
    name = _ball_spec(monkeypatch, b"scripted")
    monkeypatch.setattr(models, "default_weights_dir", lambda: tmp_path / "cache")
    with pytest.raises(models.WeightsMissingError, match="cache"):
        models.load_ball_heatmap(ModelConfig(ball_model=name))


def test_the_trained_ball_model_is_registered_with_its_weights_pinned():
    spec = models.model_spec("ball-heatmap-v1")
    assert spec is models.BALL_HEATMAP_V1 and spec.task == "ball_heatmap"
    assert spec.weights == "ball-heatmap-v1.pt" and len(spec.sha256) == 64


class _ArrayTensor:
    """Just enough of a torch tensor, over numpy, for the region path."""

    def __init__(self, array):
        import numpy as np

        self.array = np.asarray(array)
        self.shape = self.array.shape

    def permute(self, *order):
        return _ArrayTensor(self.array.transpose(order))

    def float(self):
        return _ArrayTensor(self.array.astype("float32"))

    def __truediv__(self, other):
        return _ArrayTensor(self.array / other)

    def reshape(self, *shape):
        return _ArrayTensor(self.array.reshape(shape))

    def __getitem__(self, key):
        return _ArrayTensor(self.array[key])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def _region_torch(loaded: list, honest: bool = True):
    """A stand-in torch whose module has a `net`; the wrapper is the net plus a sigmoid.

    The "network" returns the red channel of the middle frame (as logits)
    when `honest`, and of the first frame otherwise - so a wrapper and a
    region path that disagree can be told apart.
    """
    import numpy as np

    def sigmoid(tensor):
        return _ArrayTensor(1 / (1 + np.exp(-tensor.array)))

    def net(planes):
        channel = 3 if honest else 0
        return _ArrayTensor(planes.array[:, channel : channel + 1] * 4.0 - 2.0)

    class Module:
        def __init__(self):
            self.net = net

        def eval(self):
            pass

        def __call__(self, tensor):
            frames = tensor.array.transpose(0, 3, 1, 2).astype("float32") / 255.0
            logits = frames[1, 0] * 4.0 - 2.0
            return _ArrayTensor(1 / (1 + np.exp(-logits)))

    def load(path, map_location=None):
        loaded.append(path)
        return Module()

    threads = []
    torch = types.SimpleNamespace(
        jit=types.SimpleNamespace(load=load),
        no_grad=_fake_torch([]).no_grad,
        from_numpy=_ArrayTensor,
        sigmoid=sigmoid,
        set_num_threads=threads.append,
    )
    torch.threads = threads
    return torch


def test_a_region_runs_through_the_network_exactly_as_the_wrapper_would(monkeypatch, tmp_path):
    import numpy as np

    name = _ball_spec(monkeypatch, b"scripted")
    (tmp_path / "ball.pt").write_bytes(b"scripted")
    torch = _region_torch([])
    monkeypatch.setattr(models, "import_backend", lambda backend: torch)

    loaded = models.load_ball_heatmap(
        ModelConfig(ball_model=name, weights_dir=tmp_path), threads=2, input_size=(16, 8)
    )

    assert torch.threads == [2] and loaded.model.can_crop
    frames = np.random.default_rng(1).integers(0, 256, (3, 8, 16, 3), np.uint8)
    region = loaded.model.predict_region(frames[:, :, 8:])
    assert region.shape == (8, 8)
    assert np.allclose(region, loaded.model.predict(frames)[:, 8:])


def test_a_network_that_does_not_reproduce_the_wrapper_is_refused(monkeypatch, tmp_path):
    name = _ball_spec(monkeypatch, b"scripted")
    (tmp_path / "ball.pt").write_bytes(b"scripted")
    monkeypatch.setattr(models, "import_backend", lambda backend: _region_torch([], honest=False))

    with pytest.raises(models.ModelError, match="region crops cannot be trusted"):
        models.load_ball_heatmap(ModelConfig(ball_model=name, weights_dir=tmp_path))


def test_a_module_without_a_network_cannot_crop(monkeypatch, tmp_path):
    name = _ball_spec(monkeypatch, b"scripted")
    (tmp_path / "ball.pt").write_bytes(b"scripted")
    monkeypatch.setattr(models, "import_backend", lambda backend: _fake_torch([]))

    loaded = models.load_ball_heatmap(ModelConfig(ball_model=name, weights_dir=tmp_path))

    assert not loaded.model.can_crop


# --- ball-heatmap-v2: two pinned ONNX stages, loaded through onnxruntime -----------


class _Node:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def __init__(
        self,
        path,
        options,
        providers,
        inputs=("frames", "background"),
        shape=(3, 4, 3),
        used=None,
    ):
        self.path, self.options, self.providers = path, options, providers
        self._inputs, self._shape = inputs, shape
        # What the session reports it runs on; onnxruntime may drop a provider.
        self._used = used
        self.fed = []

    def get_providers(self):
        return list(self.providers if self._used is None else self._used)

    def get_inputs(self):
        return [_Node(name) for name in self._inputs]

    def run(self, outputs, feed):
        import numpy as np

        self.fed.append((outputs, {k: (v.dtype, v.shape) for k, v in feed.items()}))
        return [np.full(self._shape, 0.5, dtype=np.float32)]


class _ConfigurableOptions:
    intra_op_num_threads = 0
    graph_optimization_level = None

    def __init__(self):
        self.entries = {}

    def add_session_config_entry(self, key, value):
        self.entries[key] = value


def _fake_onnxruntime(opened: list, **session):
    def open_session(path, options, providers):
        made = _FakeSession(path, options, providers, **session)
        opened.append(made)
        return made

    return types.SimpleNamespace(
        SessionOptions=_ConfigurableOptions,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="all"),
        InferenceSession=open_session,
        __version__="9.9",
    )


def _v2_specs(monkeypatch, coarse=b"coarse", fine=b"fine"):
    """Registers a two-stage ball model pinned to the two payloads."""
    fine_spec = models.ModelSpec(
        name="v2-fine",
        task="ball_peaks_fine",
        backend="onnxruntime",
        weights="f.onnx",
        release="r",
        licence="first-party",
        sha256=hashlib.sha256(fine).hexdigest(),
    )
    spec = models.ModelSpec(
        name="v2-test",
        task="ball_peaks",
        backend="onnxruntime",
        weights="c.onnx",
        release="r",
        licence="first-party",
        sha256=hashlib.sha256(coarse).hexdigest(),
        companion="v2-fine",
    )
    monkeypatch.setitem(models.REGISTRY, fine_spec.name, fine_spec)
    monkeypatch.setitem(models.REGISTRY, spec.name, spec)
    return spec.name


def _v2_files(folder):
    (folder / "c.onnx").write_bytes(b"coarse")
    (folder / "f.onnx").write_bytes(b"fine")


def test_v2_loads_both_pinned_stages_on_the_cpu(monkeypatch, tmp_path):
    import numpy as np

    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    monkeypatch.setattr(models, "import_backend", lambda backend: _fake_onnxruntime(opened))

    loaded = models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path), threads=4)

    assert loaded.source == "v2-test@r" and isinstance(loaded.model, models.TwoStagePeaks)
    assert [Path(s.path).name for s in opened] == ["c.onnx", "f.onnx"]
    assert opened[0].providers == ["CPUExecutionProvider"]
    assert opened[0].options.intra_op_num_threads == 4
    assert opened[0].options.graph_optimization_level == "all"
    frames = np.zeros((3, 8, 16, 3), np.uint8)
    peaks = loaded.model.fine.peaks(frames, frames[0])
    assert peaks.shape == (3, 4, 3) and peaks.dtype == float
    assert opened[1].fed[0] == (
        ["peaks"],
        {"frames": (np.uint8, (3, 8, 16, 3)), "background": (np.uint8, (8, 16, 3))},
    )


def test_v2_refuses_a_missing_or_unpinned_stage_before_importing_onnxruntime(
    monkeypatch, tmp_path
):
    name = _v2_specs(monkeypatch)
    monkeypatch.setattr(models, "import_backend", lambda backend: pytest.fail("imported"))
    config = ModelConfig(ball_model=name, weights_dir=tmp_path)
    (tmp_path / "c.onnx").write_bytes(b"coarse")
    with pytest.raises(models.WeightsMissingError, match="f.onnx"):
        models.load_ball_peaks(config)
    (tmp_path / "f.onnx").write_bytes(b"tampered")
    with pytest.raises(models.WeightsChecksumError, match="v2-fine"):
        models.load_ball_peaks(config)


def test_v2_threads_are_left_alone_unless_asked(monkeypatch, tmp_path):
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    monkeypatch.setattr(models, "import_backend", lambda backend: _fake_onnxruntime(opened))
    models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))
    assert opened[0].options.intra_op_num_threads == 0


def test_a_stage_with_the_wrong_inputs_or_outputs_is_refused():
    import numpy as np

    with pytest.raises(models.ModelError, match="'frames' and 'background'"):
        models.OnnxPeaks(_FakeSession("x", None, None, inputs=("images",)))
    stage = models.OnnxPeaks(_FakeSession("x", None, None, shape=(4, 4)))
    with pytest.raises(models.ModelError, match="shape"):
        stage.peaks(np.zeros((3, 2, 2, 3)), np.zeros((2, 2, 3)))


def test_v1_and_v2_loaders_refuse_each_others_models(tmp_path):
    with pytest.raises(models.ModelError, match="load_ball_peaks"):
        models.load_ball_heatmap(ModelConfig(ball_model="ball-heatmap-v2", weights_dir=tmp_path))
    with pytest.raises(models.ModelError, match="not a two-stage"):
        models.load_ball_peaks(ModelConfig(ball_model="ball-heatmap-v1", weights_dir=tmp_path))


def test_v2_is_registered_pinned_fp32_only():
    spec = models.model_spec("ball-heatmap-v2")
    fine = models.model_spec(spec.companion)
    assert spec is models.BALL_HEATMAP_V2 and fine is models.BALL_HEATMAP_V2_FINE
    assert spec.weights == "ball-heatmap-v2-coarse.onnx"
    assert fine.weights == "ball-heatmap-v2-fine.onnx"
    assert len(spec.sha256) == 64 and len(fine.sha256) == 64
    assert not any("int8" in (s.weights or "") for s in models.REGISTRY.values())
    compat = models.model_spec("ball-heatmap-v2-compat")
    assert compat.task == "ball_heatmap" and compat.backend == "torch"


def _runtime_with(opened, available=None, **session):
    runtime = _fake_onnxruntime(opened, **session)
    if available is not None:
        runtime.get_available_providers = lambda: list(available)
    return runtime


_NO_SPIN = {
    "session.intra_op.allow_spinning": "0",
    "session.inter_op.allow_spinning": "0",
}


def test_v2_runs_on_the_cpu_with_sleeping_threads_by_default(monkeypatch, tmp_path):
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    runtime = _runtime_with(opened, available=["CPUExecutionProvider", "CUDAExecutionProvider"])
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    loaded = models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))

    assert [s.providers for s in opened] == [["CPUExecutionProvider"]] * 2
    assert opened[0].options.entries == _NO_SPIN
    # Sleeping threads never enter the provenance name either.
    assert loaded.source == "v2-test@r"


@pytest.mark.parametrize(
    ("value", "spins"), [("0", True), (" 0 ", True), ("1", False), ("", False)]
)
def test_no_spin_variable_zero_turns_spinning_back_on(monkeypatch, tmp_path, value, spins):
    monkeypatch.setenv(models.ORT_NO_SPIN_ENV, value)
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    monkeypatch.setattr(models, "import_backend", lambda backend: _runtime_with(opened))

    models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))

    assert models.ort_threads_spin() is spins
    assert opened[0].options.entries == ({} if spins else _NO_SPIN)


def test_v2_runs_on_the_providers_asked_for_with_the_cpu_kept_last(monkeypatch, tmp_path):
    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, " CUDAExecutionProvider ")
    monkeypatch.setenv(models.ORT_NO_SPIN_ENV, "1")
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    runtime = _runtime_with(opened, available=["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    loaded = models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))

    assert [s.providers for s in opened] == [["CUDAExecutionProvider", "CPUExecutionProvider"]] * 2
    assert opened[0].options.entries == _NO_SPIN
    # The provider never enters the provenance name, so checkpoints restage anywhere.
    assert loaded.source == "v2-test@r"
    # The timing file reads what the sessions themselves report.
    assert timing.onnx_providers(loaded.model) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_a_gpu_session_that_silently_fell_back_to_the_cpu_is_an_error(monkeypatch, tmp_path):
    # onnxruntime lists CUDA as available but opens the session on the CPU
    # when the CUDA/cuDNN libraries cannot be loaded.
    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CUDAExecutionProvider")
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    runtime = _runtime_with(
        opened,
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        used=["CPUExecutionProvider"],
    )
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    with pytest.raises(models.ModelError) as raised:
        models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))

    message = str(raised.value)
    assert "asked for CUDAExecutionProvider" in message
    assert "c.onnx on CPUExecutionProvider" in message
    assert "cuDNN" in message and models.ORT_PROVIDERS_ENV in message
    assert len(opened) == 1  # refused at the first stage, the second never opened


def test_a_session_reporting_no_providers_cannot_pass_for_a_gpu_one(monkeypatch, tmp_path):
    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CUDAExecutionProvider")
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    runtime = _runtime_with([], available=["CUDAExecutionProvider", "CPUExecutionProvider"])

    def silent_session(path, options, providers):
        session = _FakeSession(path, options, providers)
        session.get_providers = None
        return session

    runtime.InferenceSession = silent_session
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    with pytest.raises(models.ModelError, match="no reported provider"):
        models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))


def test_the_cpu_asked_for_by_name_needs_no_gpu_check(monkeypatch, tmp_path):
    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CPUExecutionProvider")
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    runtime = _runtime_with(opened, available=["CPUExecutionProvider"])
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    loaded = models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))

    assert timing.onnx_providers(loaded.model) == ["CPUExecutionProvider"]


def test_a_provider_this_build_lacks_is_an_error_not_a_silent_cpu_run(monkeypatch, tmp_path):
    monkeypatch.setenv(models.ORT_PROVIDERS_ENV, "CUDAExecutionProvider")
    name = _v2_specs(monkeypatch)
    _v2_files(tmp_path)
    opened = []
    runtime = _runtime_with(opened, available=["CPUExecutionProvider"])
    monkeypatch.setattr(models, "import_backend", lambda backend: runtime)

    with pytest.raises(models.BackendMissingError, match="CUDAExecutionProvider"):
        models.load_ball_peaks(ModelConfig(ball_model=name, weights_dir=tmp_path))
    assert opened == []


def test_torch_threads_can_be_capped(monkeypatch):
    threads = []
    torch = types.SimpleNamespace(set_num_threads=threads.append)
    monkeypatch.setattr(models, "import_backend", lambda name: torch)
    models.limit_torch_threads(2)
    assert threads == [2]


def test_a_torch_thread_cap_below_one_is_refused(monkeypatch):
    monkeypatch.setattr(models, "import_backend", lambda name: pytest.fail("imported"))
    with pytest.raises(ValueError):
        models.limit_torch_threads(0)


@pytest.mark.parametrize(
    ("backend", "says", "never"),
    [
        ("ultralytics", "download it again", None),
        ("onnxruntime", "copy the pinned", "download it again"),
        ("torch", "copy the pinned", "download it again"),
    ],
)
def test_a_checksum_mismatch_gives_advice_that_can_work(tmp_path, backend, says, never):
    """Only the Ultralytics models are ever downloaded; a damaged first-party ball
    model told to 'delete the file to download it again' would just be missing."""
    from tracking.models import ModelSpec, WeightsChecksumError, _verify

    path = tmp_path / "w.bin"
    path.write_bytes(b"not the pinned weights")
    spec = ModelSpec("m", "ball_heatmap", backend, "w.bin", "r1", "first-party", "0" * 64)
    with pytest.raises(WeightsChecksumError) as error:
        _verify(path, spec)
    assert says in str(error.value)
    if never:
        assert never not in str(error.value)
