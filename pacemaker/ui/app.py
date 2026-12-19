from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pacemaker import DATA_DIR, PROJECT_ROOT
from pacemaker.core.classifier import (
    MAX_VALID_BPM,
    MIN_SIGNAL_SNR_DB,
    MIN_VALID_BPM,
    REAL_ARTERIAL_SYNC,
    REAL_PROB_THRESHOLD,
)
from pacemaker.ui.theme import (
    ACCENT_FAKE,
    ACCENT_INFO,
    ACCENT_REAL,
    ACCENT_WARN,
    APP_STYLESHEET,
    ROI_STYLES,
    THEME_CALIBRATING,
    THEME_FAKE,
    THEME_IDLE,
    THEME_REAL,
    THEME_SEARCHING,
    THEME_STREAM_DONE,
    VerdictTheme,
    active_button_style,
)
from pacemaker.ui.widgets import CheckPill, MetricCard, PulseWaveWidget, SignalBar, WaveState
from pacemaker.ui.worker import VideoWorker

DEMO_SAMPLES: tuple[tuple[str, str], ...] = (
    ("Real Human", "real_human.mp4"),
    ("Sora", "fake_sora.mp4"),
    ("Runway", "fake_runway.mp4"),
    ("Kling", "fake_kling.mp4"),
    ("Pika", "fake_pika.mp4"),
)


def _draw_corner_box(
    canvas: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]
) -> None:
    """Draw clean forensic corner brackets instead of heavy full-outline rectangles."""
    x1, y1, x2, y2 = box
    arm = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
    corners = (
        ((x1, y1), (x1 + arm, y1), (x1, y1 + arm)),
        ((x2, y1), (x2 - arm, y1), (x2, y1 + arm)),
        ((x1, y2), (x1 + arm, y2), (x1, y2 - arm)),
        ((x2, y2), (x2 - arm, y2), (x2, y2 - arm)),
    )
    for origin, horiz, vert in corners:
        cv2.line(canvas, origin, horiz, color, 2, cv2.LINE_AA)
        cv2.line(canvas, origin, vert, color, 2, cv2.LINE_AA)


class PacemakerApp(QMainWindow):
    """Presentation-grade forensic dashboard for live webcam and video deepfake analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PACEMAKER — Clinical rPPG Deepfake Forensics")
        self.resize(1320, 820)
        self.setStyleSheet(APP_STYLESHEET)
        self._worker: VideoWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 18)
        root.setSpacing(14)

        root.addLayout(self._create_header())
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._create_video_panel(), stretch=11)
        body.addWidget(self._create_dashboard_panel(), stretch=8)
        root.addLayout(body, stretch=1)

    def _create_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        lbl_title = QLabel("PACEMAKER")
        lbl_title.setStyleSheet("font-size: 24px; font-weight: 900; letter-spacing: 2px;")
        lbl_sub = QLabel("REMOTE PHOTOPLETHYSMOGRAPHY (rPPG)  ·  DEEPFAKE FORENSICS")
        lbl_sub.setStyleSheet(
            f"font-size: 11px; font-weight: 700; color: {ACCENT_REAL}; letter-spacing: 1.4px;"
        )
        titles.addWidget(lbl_title)
        titles.addWidget(lbl_sub)
        header.addLayout(titles)
        header.addStretch()

        self.btn_camera = QPushButton("●  Live Camera")
        self.btn_camera.clicked.connect(self._start_camera)
        self.btn_video = QPushButton("Open Video")
        self.btn_video.clicked.connect(self._choose_video)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_feed)

        for button in (self.btn_camera, self.btn_video, self.btn_stop):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(button)
        return header

    def _create_video_panel(self) -> QFrame:
        card = QFrame(objectName="panelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        self.video_label = QLabel("Select Live Camera, Open Video, or a quick demo below")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(520, 380)
        self.video_label.setStyleSheet(
            "background-color: #070B10; color: #64748B; font-size: 14px; "
            "border: 1px solid #1A2433; border-radius: 10px;"
        )
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.video_label, stretch=1)

        meta_row = QHBoxLayout()
        self.lbl_source = QLabel("Source: Idle")
        self.lbl_source.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
        self.lbl_fps = QLabel("WINDOW 8.0s  ·  30 Hz RESAMPLED")
        self.lbl_fps.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700;")
        meta_row.addWidget(self.lbl_source)
        meta_row.addStretch()
        meta_row.addWidget(self.lbl_fps)
        layout.addLayout(meta_row)

        layout.addLayout(self._create_demo_strip())
        return card

    def _create_demo_strip(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(6)
        lbl_demo = QLabel("QUICK DEMO:")
        lbl_demo.setStyleSheet("color: #64748B; font-size: 10px; font-weight: 800; letter-spacing: 0.8px;")
        strip.addWidget(lbl_demo)
        samples_dir = DATA_DIR / "samples"
        for label, filename in DEMO_SAMPLES:
            path = samples_dir / filename
            chip = QPushButton(label, objectName="demoChip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setEnabled(path.is_file())
            chip.clicked.connect(lambda _checked, p=path, name=label: self._launch_sample(p, name))
            strip.addWidget(chip)
        strip.addStretch()
        return strip

    def _create_dashboard_panel(self) -> QFrame:
        panel = QFrame(objectName="panelCard")
        dash = QVBoxLayout(panel)
        dash.setContentsMargins(16, 16, 16, 16)
        dash.setSpacing(12)

        dash.addWidget(self._create_verdict_card())
        dash.addLayout(self._create_metric_grid())
        dash.addWidget(self._create_waveform_section(), stretch=1)
        dash.addWidget(self._create_evidence_card())
        return panel

    def _create_verdict_card(self) -> QFrame:
        self.verdict_card = QFrame()
        vbox = QVBoxLayout(self.verdict_card)
        vbox.setContentsMargins(14, 12, 14, 12)
        vbox.setSpacing(6)

        top = QHBoxLayout()
        self.lbl_verdict = QLabel()
        self.lbl_confidence_badge = QLabel("READY")
        self.lbl_confidence_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.lbl_verdict)
        top.addStretch()
        top.addWidget(self.lbl_confidence_badge)

        self.lbl_verdict_desc = QLabel()
        self.lbl_verdict_desc.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)

        vbox.addLayout(top)
        vbox.addWidget(self.lbl_verdict_desc)
        vbox.addWidget(self.progress_bar)
        self._apply_verdict("SYSTEM READY", "Awaiting live camera or video input.", THEME_IDLE)
        return self.verdict_card

    def _create_metric_grid(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(8)
        self.card_bpm = MetricCard("HEART RATE", "BPM (48–140)", ACCENT_REAL)
        self.card_coherence = MetricCard("COHERENCE", "Forehead ↔ Cheeks", ACCENT_INFO)
        self.card_prominence = MetricCard("PROMINENCE", "Peak / Median", ACCENT_WARN)
        self.card_snr = MetricCard("CARDIAC SNR", "dB in 45–144 BPM", "#A78BFA")
        grid.addWidget(self.card_bpm, 0, 0)
        grid.addWidget(self.card_coherence, 0, 1)
        grid.addWidget(self.card_prominence, 1, 0)
        grid.addWidget(self.card_snr, 1, 1)
        return grid

    def _create_waveform_section(self) -> QFrame:
        frame = QFrame(objectName="evidenceCard")
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(6)

        header = QHBoxLayout()
        lbl_wave = QLabel("LIVE BLOOD VOLUME PULSE (POS + CHROM)")
        lbl_wave.setStyleSheet(
            "font-size: 10px; font-weight: 800; color: #94A3B8; letter-spacing: 0.8px; border: none;"
        )
        lbl_band = QLabel("0.75–2.40 Hz")
        lbl_band.setStyleSheet("font-size: 10px; font-weight: 700; color: #64748B; border: none;")
        header.addWidget(lbl_wave)
        header.addStretch()
        header.addWidget(lbl_band)

        self.wave_widget = PulseWaveWidget()
        vbox.addLayout(header)
        vbox.addWidget(self.wave_widget, stretch=1)
        return frame

    def _create_evidence_card(self) -> QFrame:
        card = QFrame(objectName="evidenceCard")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(12, 10, 12, 10)
        vbox.setSpacing(8)

        lbl_head = QLabel("BIOMETRIC EVIDENCE BREAKDOWN  ·  GRADIENT BOOSTING + NFI RULES")
        lbl_head.setStyleSheet(
            "font-size: 10px; font-weight: 800; color: #64748B; letter-spacing: 0.7px; border: none;"
        )
        self.bar_prob = SignalBar("Authenticity Score  P(Real)", marker_ratio=REAL_PROB_THRESHOLD)
        self.bar_cfl = SignalBar("Forehead ↔ Left Cheek Sync (c_fl)", marker_ratio=0.5)
        self.bar_cfr = SignalBar("Forehead ↔ Right Cheek Sync (c_fr)", marker_ratio=0.5)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        self.pill_sync = CheckPill("Arterial Sync")
        self.pill_snr = CheckPill("Signal SNR")
        self.pill_hr = CheckPill("HR Range")
        for pill in (self.pill_sync, self.pill_snr, self.pill_hr):
            pills_row.addWidget(pill)

        vbox.addWidget(lbl_head)
        vbox.addWidget(self.bar_prob)
        vbox.addWidget(self.bar_cfl)
        vbox.addWidget(self.bar_cfr)
        vbox.addLayout(pills_row)
        return card

    def _apply_verdict(self, title: str, description: str, theme: VerdictTheme) -> None:
        self.lbl_verdict.setText(title)
        self.lbl_verdict_desc.setText(description)
        self.verdict_card.setStyleSheet(
            f"QFrame {{ background-color: {theme.background}; "
            f"border: 1.5px solid {theme.border}; border-radius: 12px; }}"
        )
        self.lbl_verdict.setStyleSheet(
            f"font-size: 20px; font-weight: 900; color: {theme.title_color}; "
            "letter-spacing: 0.5px; border: none;"
        )
        self.lbl_verdict_desc.setStyleSheet(
            f"font-size: 12px; color: {theme.description_color}; border: none;"
        )
        self.lbl_confidence_badge.setStyleSheet(
            f"background-color: {theme.badge_bg}; color: {theme.badge_fg}; "
            "border-radius: 6px; padding: 4px 10px; font-size: 12px; font-weight: 800; border: none;"
        )

    def _launch_worker(self, source: int | str, label: str, active_btn: QPushButton) -> None:
        self._stop_feed()
        self.lbl_source.setText(f"Source: {label}")
        active_btn.setStyleSheet(active_button_style(ACCENT_REAL))
        self.btn_stop.setEnabled(True)

        self._worker = VideoWorker(source)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.finished.connect(self._on_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

    def _start_camera(self) -> None:
        self._launch_worker(0, "Live Webcam (/dev/video0)", self.btn_camera)

    def _launch_sample(self, path: Path, label: str) -> None:
        if path.is_file():
            self._launch_worker(str(path), f"Demo · {label} ({path.name})", self.btn_video)

    def _choose_video(self) -> None:
        samples_dir = DATA_DIR / "samples"
        start_dir = samples_dir if samples_dir.is_dir() else PROJECT_ROOT
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Video File",
            str(start_dir),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if file_path:
            self._launch_worker(file_path, Path(file_path).name, self.btn_video)

    def _stop_feed(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self.btn_stop.setEnabled(False)
        self.btn_camera.setStyleSheet("")
        self.btn_video.setStyleSheet("")

    def _on_frame(self, frame: np.ndarray, rois: dict[str, tuple[int, int, int, int]]) -> None:
        if frame is None or frame.size == 0:
            return

        canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        for region, box in rois.items():
            color, text = ROI_STYLES.get(region, ((129, 185, 16), region))
            _draw_corner_box(canvas, box, color)
            cv2.putText(
                canvas, text, (box[0], max(15, box[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
            )

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def _on_metrics(self, res: dict[str, Any]) -> None:
        if res.get("no_face"):
            self.progress_bar.setVisible(False)
            self.lbl_confidence_badge.setText("NO FACE")
            self._apply_verdict("SEARCHING FOR FACE", "Center a face in frame to lock ROIs.", THEME_SEARCHING)
            return

        if res.get("fps"):
            self.lbl_fps.setText(f"{res['fps']:.1f} FPS  ·  WINDOW 8.0s  ·  30 Hz RESAMPLED")

        if res.get("calibrating"):
            self._show_calibrating_state(res)
            return

        self._show_verdict_state(res)

    def _show_calibrating_state(self, res: dict[str, Any]) -> None:
        progress = int(res.get("progress", 0))
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(progress)
        self.lbl_confidence_badge.setText(f"{progress}%")
        self._apply_verdict(
            "CALIBRATING SIGNAL",
            "Collecting 8-second facial blood-flow window. Hold still.",
            THEME_CALIBRATING,
        )
        for card in (self.card_bpm, self.card_coherence, self.card_prominence, self.card_snr):
            card.set_value("—")
        for pill in (self.pill_sync, self.pill_snr, self.pill_hr):
            pill.set_idle()
        self.wave_widget.update_wave(res.get("pulse_wave"), WaveState.CALIBRATING)

    def _show_verdict_state(self, res: dict[str, Any]) -> None:
        self.progress_bar.setVisible(False)
        is_real = bool(res.get("is_real", False))
        bpm = float(res.get("bpm", 0.0))
        coh = float(res.get("coherence", 0.0))
        prom = float(res.get("prominence", 0.0))
        snr = float(res.get("snr_db", 0.0))
        prob_real = float(res.get("prob_real", 0.0))
        c_fl = float(res.get("c_fl", 0.0))
        c_fr = float(res.get("c_fr", 0.0))
        conf = float(res.get("confidence", 0.0))

        self.card_bpm.set_value(f"{bpm:.1f}")
        self.card_coherence.set_value(f"{coh:+.2f}")
        self.card_prominence.set_value(f"{prom:.1f}x")
        self.card_snr.set_value(f"{snr:+.1f}")
        self.wave_widget.update_wave(res.get("pulse_wave"), WaveState.REAL if is_real else WaveState.FAKE)

        self.bar_prob.set_reading(f"{prob_real * 100:.1f}%", prob_real, ACCENT_REAL if prob_real >= REAL_PROB_THRESHOLD else ACCENT_FAKE)
        self.bar_cfl.set_reading(f"{c_fl:+.2f}", (c_fl + 1.0) / 2.0, ACCENT_REAL if c_fl >= REAL_ARTERIAL_SYNC else ACCENT_WARN if c_fl >= 0 else ACCENT_FAKE)
        self.bar_cfr.set_reading(f"{c_fr:+.2f}", (c_fr + 1.0) / 2.0, ACCENT_REAL if c_fr >= REAL_ARTERIAL_SYNC else ACCENT_WARN if c_fr >= 0 else ACCENT_FAKE)

        self.pill_sync.set_passed(max(c_fl, c_fr) >= REAL_ARTERIAL_SYNC)
        self.pill_snr.set_passed(snr >= MIN_SIGNAL_SNR_DB)
        self.pill_hr.set_passed(MIN_VALID_BPM <= bpm <= MAX_VALID_BPM)

        self.lbl_confidence_badge.setText(f"{conf:.1f}%")
        if is_real:
            self._apply_verdict("REAL HUMAN", "Synchronous arterial pulse verified across facial ROIs.", THEME_REAL)
        else:
            self._apply_verdict("DEEPFAKE DETECTED", "No coherent cardiovascular pulse detected under facial skin.", THEME_FAKE)

    def _on_error(self, msg: str) -> None:
        self.progress_bar.setVisible(False)
        self.lbl_confidence_badge.setText("ERROR")
        self._apply_verdict("FEED ERROR", msg, THEME_FAKE)

    def _on_finished(self) -> None:
        self._stop_feed()
        self.progress_bar.setVisible(False)
        self.lbl_confidence_badge.setText("DONE")
        self._apply_verdict("STREAM COMPLETE", "Select another camera or video source.", THEME_STREAM_DONE)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self._stop_feed()
        if event is not None:
            event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = PacemakerApp()
    window.show()
    sys.exit(app.exec())
