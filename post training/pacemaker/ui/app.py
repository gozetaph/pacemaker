import os
import sys
import time
import traceback
import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QFrame, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPointF
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush, QLinearGradient

from pacemaker.core.detector import FaceTracker
from pacemaker.core.rppg import process_signals, FpsTracker, LiveDigitalFilter
from pacemaker.core.features import extract_features
from pacemaker.core.classifier import DeepfakeClassifier


class PulseWaveWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(130)
        self._signal = np.zeros(120, dtype=np.float32)
        self._is_real = None

    def update_wave(self, wave_data, is_real):
        if wave_data is not None and len(wave_data) > 0:
            if len(wave_data) > 120:
                self._signal = np.array(wave_data[-120:], dtype=np.float32)
            else:
                pad = np.zeros(120 - len(wave_data), dtype=np.float32)
                self._signal = np.concatenate([pad, wave_data])
            self._is_real = is_real
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        painter.fillRect(0, 0, w, h, QColor(13, 17, 23))

        painter.setPen(QPen(QColor(30, 38, 50), 1, Qt.PenStyle.DashLine))
        painter.drawLine(0, h // 2, w, h // 2)
        painter.drawLine(0, h // 4, w, h // 4)
        painter.drawLine(0, 3 * h // 4, w, 3 * h // 4)

        if len(self._signal) < 2:
            return

        sig = self._signal
        max_val = max(0.1, float(np.max(np.abs(sig))))
        norm_sig = sig / max_val

        pts = []
        n = len(norm_sig)
        for i, val in enumerate(norm_sig):
            x = (i / (n - 1)) * w
            y = (h / 2.0) - (val * (h * 0.40))
            pts.append(QPointF(x, y))

        if self._is_real is True:
            color = QColor(0, 229, 160)
            fill_color = QColor(0, 229, 160, 40)
        elif self._is_real is False:
            color = QColor(255, 68, 68)
            fill_color = QColor(255, 68, 68, 40)
        else:
            color = QColor(56, 189, 248)
            fill_color = QColor(56, 189, 248, 30)

        if len(pts) > 1:
            poly = [QPointF(0, h // 2)] + pts + [QPointF(w, h // 2)]
            gradient = QLinearGradient(0, 0, 0, h)
            gradient.setColorAt(0.0, fill_color)
            gradient.setColorAt(1.0, QColor(13, 17, 23, 0))
            painter.setBrush(QBrush(gradient))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(*poly)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 2))
        for i in range(len(pts) - 1):
            painter.drawLine(pts[i], pts[i + 1])


class VideoWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray, dict)
    metrics_ready = pyqtSignal(dict)
    finished = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, source, loop=True):
        super().__init__()
        self.source = source
        self.loop = loop and isinstance(source, str)
        self._running = True

    def stop(self):
        self._running = False
        self.wait(1500)

    def run(self):
        try:
            is_camera = not isinstance(self.source, str) or (isinstance(self.source, str) and self.source.isdigit())
            cap = cv2.VideoCapture(int(self.source) if is_camera else self.source)
            if not cap.isOpened():
                self.error_occurred.emit(f"Could not open feed: {self.source}")
                self.finished.emit()
                return

            nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if nominal_fps < 5.0 or nominal_fps > 120.0 or np.isnan(nominal_fps):
                nominal_fps = 30.0

            tracker = FaceTracker()
            classifier = DeepfakeClassifier()
            fps_tracker = FpsTracker(maxlen=30)
            live_filter = LiveDigitalFilter(fps=nominal_fps)
            live_wave_buffer = []

            raw_signals = {"forehead": [], "left_cheek": [], "right_cheek": []}
            timestamps = []
            target_duration = 5.0  # seconds

            while self._running:
                t_loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if self.loop and self._running:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        break

                actual_fps = fps_tracker.tick()
                live_filter.update_fps(actual_fps)
                t_now = time.time()
                rois, roi_means = tracker.detect_and_extract_rois(frame)

                if rois is not None and roi_means is not None:
                    timestamps.append(t_now)
                    for k in raw_signals:
                        raw_signals[k].append(roi_means[k])

                    # Stream live filtered cardiac pulse sample (yarppg digital_filter concept)
                    instant_signal = float(roi_means["forehead"][1] + roi_means["left_cheek"][1] + roi_means["right_cheek"][1]) / 3.0
                    live_sample = live_filter.process(instant_signal)
                    live_wave_buffer.append(live_sample)
                    if len(live_wave_buffer) > 120:
                        live_wave_buffer.pop(0)

                    # Slide window keeping target_duration of data
                    while len(timestamps) > 2 and (timestamps[-1] - timestamps[1]) > target_duration:
                        timestamps.pop(0)
                        for k in raw_signals:
                            raw_signals[k].pop(0)

                    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0

                    if duration >= target_duration and len(timestamps) >= 15:
                        calc_fps = (len(timestamps) - 1) / max(0.001, duration)
                        effective_fps = float(np.clip(calc_fps, 5.0, 120.0))

                        filtered = process_signals(raw_signals, effective_fps)
                        feats = extract_features(filtered, effective_fps)
                        result = classifier.predict(feats)
                        result["pulse_wave"] = np.array(live_wave_buffer, dtype=np.float32) if len(live_wave_buffer) >= 20 else feats.get("pulse_wave", np.zeros(60))
                        result["calibrating"] = False
                        result["progress"] = 100
                        result["fps"] = round(effective_fps, 1)
                        self.metrics_ready.emit(result)
                    else:
                        prog = int(min(100.0, (duration / target_duration) * 100))
                        self.metrics_ready.emit({
                            "calibrating": True,
                            "progress": prog,
                            "pulse_wave": np.array(live_wave_buffer, dtype=np.float32),
                            "fps": round(actual_fps, 1)
                        })
                else:
                    self.metrics_ready.emit({"no_face": True})

                # Optimize frame delivery to UI: downscale 4K/1080p frames to 960px to prevent GUI thread lag
                h_f, w_f = frame.shape[:2]
                if w_f > 960:
                    disp_scale = 960.0 / w_f
                    disp_w, disp_h = 960, int(h_f * disp_scale)
                    emit_frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
                    emit_rois = {
                        k: (int(v[0] * disp_scale), int(v[1] * disp_scale), int(v[2] * disp_scale), int(v[3] * disp_scale))
                        for k, v in rois.items()
                    } if rois else {}
                else:
                    emit_frame = frame
                    emit_rois = rois if rois else {}

                self.frame_ready.emit(emit_frame, emit_rois)

                # Dynamic elapsed-time frame pacing (prevents 15 FPS playback lag on high-res videos)
                if is_camera:
                    self.msleep(1)
                else:
                    elapsed_ms = (time.perf_counter() - t_loop_start) * 1000.0
                    target_delay_ms = 1000.0 / nominal_fps
                    sleep_ms = max(1, int(target_delay_ms - elapsed_ms))
                    self.msleep(sleep_ms)

            cap.release()
            self.finished.emit()

        except Exception as e:
            traceback.print_exc()
            self.error_occurred.emit(str(e))
            self.finished.emit()


class PacemakerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PACEMAKER — AI-Generated Video & Deepfake Detection via rPPG")
        self.resize(1200, 780)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #090C10;
            }
            QLabel {
                color: #FFFFFF;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }
            QFrame#card {
                background-color: #121820;
                border: 1px solid #1E293B;
                border-radius: 12px;
            }
            QPushButton {
                background-color: #1E293B;
                color: #FFFFFF;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 10px 22px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #00E5A0;
            }
        """)

        self._worker = None
        self._init_ui()

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QVBoxLayout(main_widget)
        root_layout.setContentsMargins(20, 20, 20, 20)
        root_layout.setSpacing(16)

        # Header Bar
        header_layout = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("// PACEMAKER")
        title.setStyleSheet("font-size: 26px; font-weight: 900; color: #FFFFFF; letter-spacing: 1px;")
        subtitle = QLabel("AI-GENERATED VIDEO & DEEPFAKE DETECTION VIA FACIAL BLOOD FLOW (rPPG)")
        subtitle.setStyleSheet("font-size: 12px; font-weight: 600; color: #00E5A0; letter-spacing: 1.5px;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch()

        badge = QLabel("POS + CHROM ENGINE")
        badge.setStyleSheet("""
            background-color: #16202C;
            color: #94A3B8;
            font-size: 11px;
            font-weight: bold;
            padding: 6px 12px;
            border-radius: 6px;
            border: 1px solid #1E293B;
        """)
        header_layout.addWidget(badge)
        root_layout.addLayout(header_layout)

        # 2 Main Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        self.btn_camera = QPushButton("📹  Camera Feed")
        self.btn_camera.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_camera.clicked.connect(self._start_camera)

        self.btn_video = QPushButton("📁  Video Feed")
        self.btn_video.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_video.clicked.connect(self._choose_video)

        self.btn_stop = QPushButton("⏹  Stop")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_feed)

        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_video)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addStretch()

        self.lbl_source = QLabel("No active feed selected")
        self.lbl_source.setStyleSheet("color: #64748B; font-size: 13px; font-weight: 500;")
        btn_layout.addWidget(self.lbl_source)

        root_layout.addLayout(btn_layout)

        # Content Area
        content_layout = QHBoxLayout()
        content_layout.setSpacing(16)

        # Left Panel — Video Screen
        self.video_frame = QFrame()
        self.video_frame.setObjectName("card")
        self.video_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_vbox = QVBoxLayout(self.video_frame)
        video_vbox.setContentsMargins(10, 10, 10, 10)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(480, 320)
        self.video_label.setText("Click [ 📹 Camera Feed ] or [ 📁 Video Feed ] to start detection")
        self.video_label.setStyleSheet("color: #64748B; font-size: 15px; font-weight: 500;")
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_vbox.addWidget(self.video_label)

        content_layout.addWidget(self.video_frame, stretch=6)

        # Right Panel — Forensic Dashboard
        dashboard = QFrame()
        dashboard.setObjectName("card")
        dashboard.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        dash_vbox = QVBoxLayout(dashboard)
        dash_vbox.setContentsMargins(18, 18, 18, 18)
        dash_vbox.setSpacing(14)

        # Verdict Card
        self.verdict_card = QFrame()
        self.verdict_card.setStyleSheet("""
            QFrame {
                background-color: #16202C;
                border: 2px solid #2A3B4D;
                border-radius: 10px;
                padding: 12px;
            }
        """)
        verdict_vbox = QVBoxLayout(self.verdict_card)
        verdict_vbox.setContentsMargins(12, 12, 12, 12)
        verdict_vbox.setSpacing(4)

        self.lbl_verdict_title = QLabel("SYSTEM IDLE")
        self.lbl_verdict_title.setStyleSheet("font-size: 22px; font-weight: 900; color: #94A3B8;")
        self.lbl_verdict_desc = QLabel("Awaiting camera feed or video file...")
        self.lbl_verdict_desc.setStyleSheet("font-size: 12px; color: #64748B;")
        self.lbl_verdict_desc.setWordWrap(True)

        verdict_vbox.addWidget(self.lbl_verdict_title)
        verdict_vbox.addWidget(self.lbl_verdict_desc)
        dash_vbox.addWidget(self.verdict_card)

        # Telemetry Grid
        metrics_grid = QHBoxLayout()
        metrics_grid.setSpacing(8)

        m1_card = self._create_metric_card("HEART RATE", "—", "BPM", "#00E5A0")
        self.lbl_bpm = m1_card.findChild(QLabel, "val")
        metrics_grid.addWidget(m1_card)

        m2_card = self._create_metric_card("COHERENCE", "—", "Pearson r", "#38BDF8")
        self.lbl_coherence = m2_card.findChild(QLabel, "val")
        metrics_grid.addWidget(m2_card)

        m3_card = self._create_metric_card("PROMINENCE", "—", "Peak/Med", "#F59E0B")
        self.lbl_prominence = m3_card.findChild(QLabel, "val")
        metrics_grid.addWidget(m3_card)

        dash_vbox.addLayout(metrics_grid)

        # Live Pulse Wave
        wave_header = QHBoxLayout()
        wave_title = QLabel("LIVE BLOOD VOLUME PULSE (POS + CHROM)")
        wave_title.setStyleSheet("font-size: 11px; font-weight: bold; color: #94A3B8; letter-spacing: 1px;")
        wave_header.addWidget(wave_title)
        wave_header.addStretch()
        self.lbl_wave_status = QLabel("BANDPASS 45–150 BPM")
        self.lbl_wave_status.setStyleSheet("font-size: 10px; color: #64748B; font-weight: bold;")
        wave_header.addWidget(self.lbl_wave_status)
        dash_vbox.addLayout(wave_header)

        self.wave_widget = PulseWaveWidget()
        dash_vbox.addWidget(self.wave_widget)

        # Biometric info box
        info_box = QFrame()
        info_box.setStyleSheet("background-color: #0E141C; border-radius: 8px; border: 1px solid #1E293B; padding: 10px;")
        info_vbox = QVBoxLayout(info_box)
        info_vbox.setContentsMargins(8, 8, 8, 8)
        info_title = QLabel("BIOMETRIC DISCRIMINATION PRINCIPLE")
        info_title.setStyleSheet("font-size: 11px; font-weight: bold; color: #00E5A0;")
        info_desc = QLabel(
            "• Real Human: Blood surges synchronously to forehead and cheeks (Prominence >= 2.5x, Coherence >= 0.10).\n"
            "• AI Deepfake: Synthetic pixel noise without vascular engine (Flat Prominence < 2.0x, Negative/Zero Coherence)."
        )
        info_desc.setStyleSheet("font-size: 11px; color: #94A3B8; line-height: 1.4;")
        info_vbox.addWidget(info_title)
        info_vbox.addWidget(info_desc)
        dash_vbox.addWidget(info_box)

        content_layout.addWidget(dashboard, stretch=4)
        root_layout.addLayout(content_layout)

    def _create_metric_card(self, title, val, unit, color):
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #16202C;
                border: 1px solid #1E293B;
                border-radius: 8px;
                padding: 8px;
            }
        """)
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(2)

        lbl_t = QLabel(title)
        lbl_t.setStyleSheet("font-size: 10px; font-weight: bold; color: #64748B; letter-spacing: 0.5px;")

        lbl_v = QLabel(val)
        lbl_v.setObjectName("val")
        lbl_v.setStyleSheet(f"font-size: 20px; font-weight: 900; color: {color};")

        lbl_u = QLabel(unit)
        lbl_u.setStyleSheet("font-size: 10px; color: #64748B;")

        vbox.addWidget(lbl_t)
        vbox.addWidget(lbl_v)
        vbox.addWidget(lbl_u)
        return card

    def _start_camera(self):
        self._stop_feed()
        self.lbl_source.setText("Source: Live Webcam (/dev/video0)")
        self.btn_camera.setStyleSheet("background-color: #00E5A0; color: #090C10; font-weight: bold;")
        self.btn_video.setStyleSheet("")
        self.btn_stop.setEnabled(True)

        self._worker = VideoWorker(0, loop=False)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.finished.connect(self._on_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

    def _choose_video(self):
        samples_dir = os.path.expanduser("~/Projects/pacemaker/data/samples")
        if not os.path.isdir(samples_dir):
            samples_dir = os.path.expanduser("~/Projects/pacemaker")

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Video File for Deepfake Detection",
            samples_dir,
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)"
        )
        if not path:
            return

        self._stop_feed()
        filename = os.path.basename(path)
        self.lbl_source.setText(f"Source: {filename}")
        self.btn_video.setStyleSheet("background-color: #00E5A0; color: #090C10; font-weight: bold;")
        self.btn_camera.setStyleSheet("")
        self.btn_stop.setEnabled(True)

        self._worker = VideoWorker(path, loop=True)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.finished.connect(self._on_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

    def _stop_feed(self):
        if self._worker is not None:
            self._worker.stop()
            self._worker = None

        self.btn_stop.setEnabled(False)
        self.btn_camera.setStyleSheet("")
        self.btn_video.setStyleSheet("")

    def _on_error(self, err_msg):
        self.lbl_verdict_title.setText("ERROR OPENING FEED")
        self.lbl_verdict_title.setStyleSheet("font-size: 18px; font-weight: 900; color: #FF4444;")
        self.lbl_verdict_desc.setText(err_msg)

    def _on_frame(self, frame, rois):
        display_frame = frame.copy()
        if rois:
            colors = {
                "forehead": (255, 200, 0),
                "left_cheek": (0, 229, 160),
                "right_cheek": (0, 229, 160)
            }
            labels = {
                "forehead": "ROI 1: FOREHEAD",
                "left_cheek": "ROI 2: L-CHEEK",
                "right_cheek": "ROI 3: R-CHEEK"
            }
            for k, (x1, y1, x2, y2) in rois.items():
                col = colors.get(k, (0, 255, 0))
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(
                    display_frame, labels.get(k, k),
                    (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA
                )

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        target_size = self.video_label.size()
        if target_size.width() > 10 and target_size.height() > 10:
            scaled_pix = pix.scaled(
                target_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.video_label.setPixmap(scaled_pix)
        else:
            self.video_label.setPixmap(pix)

    def _on_metrics(self, res):
        if res.get("no_face"):
            self.lbl_verdict_title.setText("SEARCHING FOR FACE...")
            self.lbl_verdict_title.setStyleSheet("font-size: 18px; font-weight: 900; color: #F59E0B;")
            self.lbl_verdict_desc.setText("Align face within the frame to sample vascular ROIs.")
            return

        fps_val = res.get("fps", 0.0)
        if fps_val > 0:
            self.lbl_wave_status.setText(f"RATE: {fps_val:.1f} FPS | BANDPASS 45–144 BPM")

        if res.get("calibrating"):
            prog = res.get("progress", 0)
            self.lbl_verdict_title.setText(f"CALIBRATING BUFFER ({prog}%)...")
            self.lbl_verdict_title.setStyleSheet("font-size: 18px; font-weight: 900; color: #38BDF8;")
            self.lbl_verdict_desc.setText("Gathering 5-second temporal rPPG window. Please keep your head steady.")
            self.verdict_card.setStyleSheet("""
                QFrame {
                    background-color: #0E1E2E;
                    border: 2px solid #0284C7;
                    border-radius: 10px;
                    padding: 12px;
                }
            """)
            self.lbl_bpm.setText("—")
            self.lbl_coherence.setText("—")
            self.lbl_prominence.setText("—")
            self.wave_widget.update_wave(res.get("pulse_wave"), None)
            return

        verdict = res.get("verdict", "FAKE")
        conf = res.get("confidence", 0.0)
        bpm = res.get("bpm", 0.0)
        coherence = res.get("coherence", 0.0)
        prominence = res.get("prominence", 0.0)

        self.lbl_bpm.setText(f"{bpm:.1f}")
        self.lbl_coherence.setText(f"{coherence:.2f}")
        self.lbl_prominence.setText(f"{prominence:.1f}x")

        is_real = verdict == "REAL"
        self.wave_widget.update_wave(res.get("pulse_wave"), is_real)

        if is_real:
            self.lbl_verdict_title.setText("✅  REAL HUMAN")
            self.lbl_verdict_title.setStyleSheet("font-size: 22px; font-weight: 900; color: #00E5A0;")
            self.lbl_verdict_desc.setText(
                f"Living subcutaneous blood flow verified across facial ROIs.\n"
                f"Statistical Authenticity Confidence: {conf:.1f}%"
            )
            self.verdict_card.setStyleSheet("""
                QFrame {
                    background-color: #06281E;
                    border: 2px solid #00E5A0;
                    border-radius: 10px;
                    padding: 12px;
                }
            """)
        else:
            self.lbl_verdict_title.setText("❌  DEEPFAKE DETECTED")
            self.lbl_verdict_title.setStyleSheet("font-size: 22px; font-weight: 900; color: #FF4444;")
            self.lbl_verdict_desc.setText(
                f"Zero biological pulse detected beneath facial pixels.\n"
                f"Spatial-temporal noise flagged with {conf:.1f}% confidence."
            )
            self.verdict_card.setStyleSheet("""
                QFrame {
                    background-color: #2D0A0A;
                    border: 2px solid #FF4444;
                    border-radius: 10px;
                    padding: 12px;
                }
            """)

    def _on_finished(self):
        self._stop_feed()
        self.lbl_verdict_title.setText("STREAM COMPLETE")
        self.lbl_verdict_title.setStyleSheet("font-size: 18px; font-weight: 900; color: #94A3B8;")
        self.lbl_verdict_desc.setText("Playback finished. Select another camera or video feed.")

    def closeEvent(self, event):
        self._stop_feed()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = PacemakerApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
