import os
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from pacemaker.ui.app import PacemakerApp
from pacemaker.ui.widgets import WAVE_DISPLAY_POINTS, PulseWaveWidget, WaveState
from pacemaker.ui.worker import MAX_DISPLAY_WIDTH, VideoWorker


class TestUiDashboard(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = PacemakerApp()

    def tearDown(self) -> None:
        self.window.close()

    def test_no_face_metric_shows_searching_banner(self) -> None:
        self.window._on_metrics({"no_face": True})
        self.assertIn("SEARCHING", self.window.lbl_verdict.text())

    def test_calibrating_metric_resets_cards_to_placeholder(self) -> None:
        self.window._on_metrics({
            "calibrating": True,
            "progress": 60,
            "fps": 29.8,
            "pulse_wave": np.linspace(-1.0, 1.0, 40),
        })
        self.assertEqual((self.window.card_bpm.value, self.window.lbl_confidence_badge.text()), ("—", "60%"))

    def test_real_verdict_populates_cards_and_updates_wave_state(self) -> None:
        self.window._on_metrics({
            "calibrating": False,
            "is_real": True,
            "confidence": 96.8,
            "prob_real": 0.968,
            "bpm": 75.9,
            "coherence": 0.70,
            "prominence": 4.2,
            "snr_db": 1.8,
            "c_fl": 0.68,
            "c_fr": 0.72,
            "fps": 30.0,
            "pulse_wave": np.sin(np.linspace(0.0, 10.0, WAVE_DISPLAY_POINTS)),
        })
        self.assertEqual(
            (
                "REAL HUMAN" in self.window.lbl_verdict.text(),
                self.window.wave_widget.state,
                self.window.card_snr.value,
                self.window.pill_sync.text().startswith("✓"),
            ),
            (True, WaveState.REAL, "+1.8", True),
        )

    def test_fake_verdict_displays_deepfake_banner(self) -> None:
        self.window._on_metrics({
            "calibrating": False,
            "is_real": False,
            "confidence": 92.4,
            "prob_real": 0.076,
            "bpm": 88.0,
            "coherence": -0.10,
            "prominence": 1.3,
            "snr_db": -3.2,
            "c_fl": -0.12,
            "c_fr": -0.08,
            "fps": 30.0,
            "pulse_wave": np.zeros(WAVE_DISPLAY_POINTS),
        })
        self.assertEqual(
            (
                "DEEPFAKE" in self.window.lbl_verdict.text(),
                self.window.wave_widget.state,
                self.window.pill_sync.text().startswith("✕"),
            ),
            (True, WaveState.FAKE, True),
        )

    def test_error_and_finished_handlers_update_verdict_banner(self) -> None:
        self.window._on_error("Camera unavailable")
        err_text = self.window.lbl_verdict.text()
        self.window._on_finished()
        done_text = self.window.lbl_verdict.text()
        self.assertEqual((err_text, done_text), ("FEED ERROR", "STREAM COMPLETE"))

    def test_on_frame_renders_bgr_and_grayscale_frames_safely(self) -> None:
        self.window._on_frame(np.zeros((240, 320), dtype=np.uint8), {"forehead": (80, 30, 140, 60)})
        self.window._on_frame(np.zeros((0, 0, 3), dtype=np.uint8), {})
        self.assertIsNotNone(self.window.video_label.pixmap())

    def test_pulse_wave_widget_paints_offscreen_and_sanitizes_non_finite_samples(self) -> None:
        widget = PulseWaveWidget()
        widget.resize(300, 140)
        widget.update_wave(None)
        widget.update_wave(np.array([0.0, float("nan"), float("inf"), -1.0]), WaveState.REAL)
        pixmap = widget.grab()
        self.assertFalse(pixmap.isNull())

    def test_video_worker_distinguishes_camera_from_path_or_file(self) -> None:
        cam_worker = VideoWorker(0)
        file_worker = VideoWorker(Path("sample.mp4"))
        self.assertEqual((cam_worker.is_camera, file_worker.is_camera), (True, False))

    def test_video_worker_emits_error_and_finished_for_missing_video_source(self) -> None:
        worker = VideoWorker("/nonexistent/missing_video.mp4")
        errors: list[str] = []
        finished_count = 0

        def _on_done() -> None:
            nonlocal finished_count
            finished_count += 1

        worker.error_occurred.connect(errors.append)
        worker.finished.connect(_on_done)
        worker.run()
        self.assertEqual((len(errors), finished_count), (1, 1))

    def test_video_worker_downscales_4k_frames_and_scales_roi_coordinates(self) -> None:
        worker = VideoWorker("sample.mp4")
        emitted: list[tuple[np.ndarray, dict]] = []
        worker.frame_ready.connect(lambda frm, boxes: emitted.append((frm, boxes)))
        frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
        worker._emit_display_frame(frame_4k, {"forehead": (1600, 400, 2000, 600)})
        out_frame, out_rois = emitted[0]
        self.assertEqual((out_frame.shape[1], out_rois["forehead"]), (MAX_DISPLAY_WIDTH, (400, 100, 500, 150)))


    def test_video_worker_streams_calibrating_and_classified_metrics_end_to_end(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        class _FakeCamCapture:
            def __init__(self) -> None:
                self._count = 0

            def isOpened(self) -> bool:
                return True

            def get(self, _prop: int) -> float:
                return 6.0

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self._count >= 50:
                    return False, None
                self._count += 1
                return True, frame

            def set(self, _prop: int, _value: float) -> None:
                pass

            def release(self) -> None:
                pass

        mock_rois = {"forehead": (80, 30, 140, 60), "left_cheek": (90, 80, 120, 110), "right_cheek": (50, 80, 80, 110)}
        mock_means = {k: np.array([130.0, 145.0, 110.0], dtype=np.float32) for k in mock_rois}
        clock = iter([idx * 0.08 for idx in range(1, 300)])
        worker = VideoWorker(0)
        emitted_metrics: list[dict] = []
        worker.metrics_ready.connect(emitted_metrics.append)
        with (
            patch("pacemaker.ui.worker.cv2.VideoCapture", return_value=_FakeCamCapture()),
            patch("pacemaker.ui.worker._set_v4l2_framerate_control"),
            patch("pacemaker.ui.worker.FaceTracker.detect_and_extract_rois", return_value=(mock_rois, mock_means)),
            patch("pacemaker.ui.worker.time.perf_counter", side_effect=lambda: next(clock)),
            patch.object(worker, "msleep"),
        ):
            worker.run()
        has_calibrating = any(m.get("calibrating") is True for m in emitted_metrics)
        has_verdict = any(m.get("calibrating") is False and "verdict" in m for m in emitted_metrics)
        self.assertEqual((has_calibrating, has_verdict), (True, True))

    def test_video_worker_resets_buffer_when_looping_video(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        worker = VideoWorker("loop.mp4")

        class _LoopOnceCapture:
            def __init__(self) -> None:
                self._step = 0

            def isOpened(self) -> bool:
                return True

            def get(self, _prop: int) -> float:
                return 30.0

            def read(self) -> tuple[bool, np.ndarray | None]:
                self._step += 1
                if self._step == 1:
                    return True, frame
                if self._step == 2:
                    return False, None
                worker._running = False
                return True, frame

            def set(self, _prop: int, _value: float) -> None:
                pass

            def release(self) -> None:
                pass

        mock_rois = {"forehead": (80, 30, 140, 60), "left_cheek": (90, 80, 120, 110), "right_cheek": (50, 80, 80, 110)}
        mock_means = {k: np.array([130.0, 145.0, 110.0], dtype=np.float32) for k in mock_rois}
        with (
            patch("pacemaker.ui.worker.cv2.VideoCapture", return_value=_LoopOnceCapture()),
            patch("pacemaker.ui.worker.FaceTracker.detect_and_extract_rois", return_value=(mock_rois, mock_means)),
            patch.object(worker, "msleep"),
        ):
            worker.run()
        self.assertEqual(len(worker._buffer.raw_rgb["forehead"]), 1)


if __name__ == "__main__":
    main()
