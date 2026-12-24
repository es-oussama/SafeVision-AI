"""Actual CPU budgets survive lazy backend setup and concurrent detector use."""

from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from src.detector import PPEDetector
from src.model_registry import PROFILES
from src.utils import ROOT, load_image


@pytest.mark.integration
@pytest.mark.parametrize("mode", list(PROFILES))
def test_real_mode_four_thread_budget_is_observed_inside_cold_and_warm_forward(mode):
    import torch
    detector = PPEDetector(mode=mode, threads=4)
    observed = []
    handle = detector.model.model.register_forward_pre_hook(
        lambda _module, _arguments: observed.append(torch.get_num_threads()))
    try:
        # Another CPU consumer changes the global setting before the first
        # lazy predictor setup, which itself previously changed it again.
        torch.set_num_threads(1)
        detector.warmup()
        assert torch.get_num_threads() == 4
        rgb = load_image((ROOT / "assets/demo/bus.jpg").read_bytes())
        detector.predict(rgb, tracking=True)
    finally:
        handle.remove()
    assert observed and set(observed) == {4}
    assert torch.get_num_threads() == 4
    assert detector.metadata["threads"] == 4
    assert detector.metadata["thread_budget_enforced"] is True
    assert "threads_effective" not in detector.metadata  # Policy is not a fabricated run measurement.


@pytest.mark.integration
def test_real_distinct_detectors_restore_their_own_budget_when_alternated():
    import torch
    one, two = PPEDetector(mode="fast", threads=1), PPEDetector(mode="fast", threads=2)
    observations = {1: [], 2: []}
    handles = [detector.model.model.register_forward_pre_hook(
        lambda _module, _arguments, expected=detector.threads: observations[expected].append(torch.get_num_threads()))
        for detector in (one, two)]
    try:
        for detector in (one, two, one):
            detector.predict(np.zeros((96, 160, 3), np.uint8))
            assert torch.get_num_threads() == detector.threads
    finally:
        for handle in handles:
            handle.remove()
    assert all(values and set(values) == {threads} for threads, values in observations.items())


@pytest.mark.parametrize("competing_operation", ["predict", "construct"])
def test_process_runtime_budget_cannot_change_during_another_detector_forward(tmp_path, monkeypatch, competing_operation):
    """Events hold a forward open while a distinct detector wants another budget.

    No checkpoints execute here: the model double reproduces lazy thread reset
    and official callbacks, while real Torch owns the process thread setting.
    """
    import torch
    import ultralytics
    from src import detector as detector_module
    from src.schemas import CLASS_NAMES
    checkpoint = tmp_path / "test.pt"
    checkpoint.write_bytes(b"test double, not model weights")
    entered, release, competitor_started, competitor_done = Event(), Event(), Event(), Event()
    models, errors, observations, competing_budgets = [], [], [], []

    class Model:
        names, ckpt = CLASS_NAMES, {"version": "test-double"}

        def __init__(self, *_args, **_kwargs):
            self.block = not models
            self.callbacks = []
            models.append(self)

        def to(self, _device):
            return self

        def add_callback(self, _event, callback):
            self.callbacks.append(callback)

        def predict(self, **_kwargs):
            torch.set_num_threads(3)  # Simulate AutoBackend/select_device lazy reset.
            for callback in self.callbacks:
                callback(self)
            observations.append(torch.get_num_threads())
            if self.block:
                entered.set()
                if not release.wait(5):
                    raise AssertionError("Test forward release timed out")
                observations.append(torch.get_num_threads())
            return [SimpleNamespace(speed={"inference": .1}, boxes=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: np.empty((0, 6), np.float32)))))]

    monkeypatch.setattr(ultralytics, "YOLO", Model)
    monkeypatch.setattr(detector_module, "validate_architecture", lambda *_: {"architecture": "YOLOv8n"})
    first = PPEDetector(checkpoint, threads=1)
    second = PPEDetector(checkpoint, threads=2) if competing_operation == "predict" else None

    def forward():
        try:
            first.predict(np.zeros((8, 8, 3), np.uint8))
        except BaseException as error:
            errors.append(error)

    def compete():
        competitor_started.set()
        try:
            if second is None:
                PPEDetector(checkpoint, threads=2)
            else:
                second.predict(np.zeros((8, 8, 3), np.uint8))
            competing_budgets.append(torch.get_num_threads())
        except BaseException as error:
            errors.append(error)
        finally:
            competitor_done.set()

    active = Thread(target=forward, daemon=True)
    competing = Thread(target=compete, daemon=True)
    active.start()
    try:
        assert entered.wait(3)
        competing.start()
        assert competitor_started.wait(3)
        assert not competitor_done.wait(.1)
        if competing_operation == "construct":
            assert len(models) == 1  # The competing constructor has not entered model setup.
    finally:
        release.set()
        active.join(5)
        if competing.ident is not None:
            competing.join(5)
    assert not active.is_alive() and not competing.is_alive() and not errors
    assert observations[:2] == [1, 1]
    # Read the budget in the execution thread itself: Windows OpenMP can keep
    # thread-specific control values, so a main-thread read is not this proof.
    assert competitor_done.is_set() and competing_budgets == [2]
