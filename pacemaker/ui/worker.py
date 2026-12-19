import collections
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from pacemaker.core.classifier import DeepfakeClassifier
from pacemaker.core.detector import Box, FaceTracker, ROI_REGIONS, empty_roi_buffers
from pacemaker.core.features import extract_features
from pacemaker.core.rppg import (
    DEFAULT_FPS,
    MAX_VALID_FPS,
    MIN_FILTER_SAMPLES,
    MIN_VALID_FPS,
    WINDOW_SECONDS,
    FpsTracker,
    LiveDigitalFilter,
    process_signals,
    resample_uniform,
    sanitize_fps,
)
from pacemaker.ui.widgets import WAVE_DISPLAY_POINTS

MAX_DISPLAY_WIDTH = 960
MAX_FRAME_GAP_SECONDS = 1.5
STOP_WAIT_MS = 1500
GREEN_CHANNEL_INDEX = 1
PROB_SMOOTH_WINDOW = 20
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_TARGET_FPS = 30.0


def _set_v4l2_framerate_control(camera_index: int, control_value: int) -> None:
    """Apply V4L2 exposure_dynamic_framerate (0=locked 30 FPS, 1=auto dynamic FPS)."""
    if not shutil.which("v4l2-ctl"):
        return
    device = f"/dev/video{camera_index}"
    if not Path(device).exists():
        return
    try:
        subprocess.run(
            ["v4l2-ctl", "-d", device, f"--set-ctrl=exposure_dynamic_framerate={control_value}"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _configure_mjpg_camera(cap: cv2.VideoCapture) -> None:
    """Request MJPG 640x480 @ 30 FPS so V4L2 cameras stream smoothly for rPPG."""
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_TARGET_FPS)


class PulseWindowBuffer:
    """Maintains a sliding 5-second history of facial RGB averages and live pulse samples."""

    def __init__(self, window_seconds: float = WINDOW_SECONDS) -> None:
        self._window_seconds = window_seconds
        self.raw_rgb = empty_roi_buffers()
        self._timestamps: list[float] = []
        self._live_wave: collections.deque[float] = collections.deque(maxlen=WAVE_DISPLAY_POINTS)

    def reset(self) -> None:
        """Clear buffered history when face tracking experiences a discontinuity."""
        self.raw_rgb = empty_roi_buffers()
        self._timestamps.clear()
        self._live_wave.clear()

    def append(
        self, timestamp: float, roi_means: dict[str, np.ndarray], filtered_green: float
    ) -> None:
        if self._timestamps and (
            timestamp < self._timestamps[-1]
            or (timestamp - self._timestamps[-1]) > MAX_FRAME_GAP_SECONDS
        ):
            self.reset()

        self._timestamps.append(timestamp)
        for region in ROI_REGIONS:
            self.raw_rgb[region].append(roi_means[region])
        self._live_wave.append(filtered_green)

        while (
            len(self._timestamps) > 2
            and (self._timestamps[-1] - self._timestamps[1]) > self._window_seconds
        ):
            self._timestamps.pop(0)
            for region in ROI_REGIONS:
                self.raw_rgb[region].pop(0)

    @property
    def duration(self) -> float:
        if len(self._timestamps) <= 1:
            return 0.0
        return self._timestamps[-1] - self._timestamps[0]

    @property
    def is_ready(self) -> bool:
        return self.duration >= self._window_seconds and len(self._timestamps) >= MIN_FILTER_SAMPLES

    @property
    def effective_fps(self) -> float:
        raw_fps = (len(self._timestamps) - 1) / max(self.duration, 1e-6)
        return float(np.clip(raw_fps, MIN_VALID_FPS, MAX_VALID_FPS))

    @property
    def progress_percent(self) -> int:
        time_ratio = self.duration / self._window_seconds
        sample_ratio = len(self._timestamps) / MIN_FILTER_SAMPLES
        return int(min(100.0, min(time_ratio, sample_ratio) * 100.0))

    @property
    def timestamps(self) -> list[float]:
        return self._timestamps

    @property
    def wave_array(self) -> np.ndarray:
        return np.asarray(self._live_wave, dtype=np.float32)


class VideoWorker(QThread):
    """Background thread that reads video frames and extracts the 5-second rPPG pulse."""

    frame_ready = pyqtSignal(np.ndarray, dict)
    metrics_ready = pyqtSignal(dict)
    finished = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, source: int | str | Path) -> None:
        super().__init__()
        self.source = source
        self.is_camera = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        self._should_loop = not self.is_camera
        self._running = True

    def stop(self) -> None:
        self._running = False
        self.wait(STOP_WAIT_MS)

    def run(self) -> None:
        try:
            cap, nominal_fps = self._open_capture()
            if cap is None:
                return

            self._setup_pipeline(nominal_fps)

            while self._running:
                loop_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if self._should_loop and self._running:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._tracker.reset()
                        self._buffer.reset()
                        self._prob_history.clear()
                        continue
                    break

                actual_fps = self._fps_tracker.tick()
                self._live_filter.update_fps(actual_fps)
                rois, roi_means = self._tracker.detect_and_extract_rois(frame)

                metrics = self._evaluate_frame(roi_means, actual_fps)
                self.metrics_ready.emit(metrics)
                self._emit_display_frame(frame, rois)
                self._pace_playback(loop_start, nominal_fps)

            cap.release()
            if self.is_camera:
                _set_v4l2_framerate_control(int(self.source), 1)
            self.finished.emit()
        except Exception as exc:
            if self.is_camera:
                _set_v4l2_framerate_control(int(self.source), 1)
            self.error_occurred.emit(str(exc))
            self.finished.emit()

    def _open_capture(self) -> tuple[cv2.VideoCapture | None, float]:
        if self.is_camera:
            cam_index = int(self.source)
            _set_v4l2_framerate_control(cam_index, 0)
            cap = cv2.VideoCapture(cam_index, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(cam_index)
            if cap.isOpened():
                _configure_mjpg_camera(cap)
        else:
            cap = cv2.VideoCapture(str(self.source))

        if not cap.isOpened():
            if self.is_camera:
                _set_v4l2_framerate_control(int(self.source), 1)
            self.error_occurred.emit(f"Could not open video source: {self.source}")
            self.finished.emit()
            return None, DEFAULT_FPS

        nominal_fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
        return cap, nominal_fps

    def _setup_pipeline(self, nominal_fps: float) -> None:
        self._tracker = FaceTracker()
        self._classifier = DeepfakeClassifier()
        self._fps_tracker = FpsTracker()
        self._live_filter = LiveDigitalFilter(fps=nominal_fps)
        self._buffer = PulseWindowBuffer()
        self._prob_history: collections.deque[float] = collections.deque(maxlen=PROB_SMOOTH_WINDOW)

    def _evaluate_frame(
        self, roi_means: dict[str, np.ndarray] | None, actual_fps: float
    ) -> dict[str, Any]:
        if roi_means is None:
            return {"no_face": True}

        green_avg = float(
            sum(roi_means[region][GREEN_CHANNEL_INDEX] for region in ROI_REGIONS)
        ) / len(ROI_REGIONS)
        filtered_green = self._live_filter.process(green_avg)
        self._buffer.append(time.perf_counter(), roi_means, filtered_green)

        if not self._buffer.is_ready:
            return {
                "calibrating": True,
                "progress": self._buffer.progress_percent,
                "pulse_wave": self._buffer.wave_array,
                "fps": round(actual_fps, 1),
            }

        resampled_rgb, uniform_fps = resample_uniform(
            self._buffer.timestamps, self._buffer.raw_rgb, target_fps=DEFAULT_FPS
        )
        filtered_signals = process_signals(resampled_rgb, uniform_fps)
        feats = extract_features(filtered_signals, uniform_fps)
        result = self._classifier.predict(feats)
        self._prob_history.append(float(result["prob_real"]))
        smoothed_prob = float(np.mean(self._prob_history))
        result["prob_real"] = round(smoothed_prob, 4)
        result["confidence"] = round(
            (smoothed_prob if result["is_real"] else max(float(result["confidence"]) / 100.0, 1.0 - smoothed_prob)) * 100.0,
            1,
        )
        result["pulse_wave"] = self._buffer.wave_array
        result["calibrating"] = False
        result["fps"] = round(self._buffer.effective_fps, 1)
        return result

    def _emit_display_frame(self, frame: np.ndarray, rois: dict[str, Box] | None) -> None:
        """Downscale >960px frames before sending to Qt so 4K videos stay smooth."""
        height, width = frame.shape[:2]
        scaled_rois: dict[str, Box] = dict(rois or {})
        if width > MAX_DISPLAY_WIDTH:
            scale = float(MAX_DISPLAY_WIDTH) / width
            target_size = (MAX_DISPLAY_WIDTH, max(1, int(height * scale)))
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            scaled_rois = {
                region: (
                    int(box[0] * scale),
                    int(box[1] * scale),
                    int(box[2] * scale),
                    int(box[3] * scale),
                )
                for region, box in scaled_rois.items()
            }
        self.frame_ready.emit(frame, scaled_rois)

    def _pace_playback(self, loop_start: float, nominal_fps: float) -> None:
        """Sleep only for the remaining frame budget so video files play at real-time speed."""
        if self.is_camera:
            self.msleep(1)
            return
        elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
        sleep_ms = max(1, int((1000.0 / nominal_fps) - elapsed_ms))
        self.msleep(sleep_ms)
