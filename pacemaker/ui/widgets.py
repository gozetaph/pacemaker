from enum import Enum

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

WAVE_DISPLAY_POINTS = 160
MIN_WAVE_HEIGHT = 128
MIN_PEAK_AMPLITUDE = 0.1
VERTICAL_AMPLITUDE_RATIO = 0.39
SIGNAL_BAR_HEIGHT = 7

WAVE_BG_COLOR = QColor(7, 11, 16)
WAVE_BG_TRANSPARENT = QColor(7, 11, 16, 0)
WAVE_MAJOR_GRID = QColor(34, 48, 66)
WAVE_MINOR_GRID = QColor(19, 28, 39)
BAR_TRACK_COLOR = QColor(14, 21, 31)
BAR_MARKER_COLOR = QColor(241, 245, 249, 170)


class WaveState(Enum):
    CALIBRATING = "calibrating"
    REAL = "real"
    FAKE = "fake"


WAVE_PALETTES: dict[WaveState, tuple[QColor, QColor]] = {
    WaveState.REAL: (QColor(16, 185, 129), QColor(16, 185, 129, 55)),
    WaveState.FAKE: (QColor(239, 68, 68), QColor(239, 68, 68, 55)),
    WaveState.CALIBRATING: (QColor(56, 189, 248), QColor(56, 189, 248, 40)),
}


class MetricCard(QFrame):
    """Compact telemetry card showing one primary rPPG measurement."""

    def __init__(self, title: str, unit: str, accent_color: str) -> None:
        super().__init__()
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        lbl_title = QLabel(title)
        lbl_title.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #64748B; letter-spacing: 0.8px; border: none;"
        )
        self.lbl_value = QLabel("—")
        self.lbl_value.setStyleSheet(
            f"font-size: 22px; font-weight: 800; color: {accent_color}; border: none;"
        )
        lbl_unit = QLabel(unit)
        lbl_unit.setStyleSheet("font-size: 10px; color: #64748B; border: none;")

        layout.addWidget(lbl_title)
        layout.addWidget(self.lbl_value)
        layout.addWidget(lbl_unit)

    def set_value(self, text: str) -> None:
        self.lbl_value.setText(text)

    @property
    def value(self) -> str:
        return self.lbl_value.text()


class _BarCanvas(QWidget):
    def __init__(self, marker_ratio: float | None = None) -> None:
        super().__init__()
        self.setFixedHeight(SIGNAL_BAR_HEIGHT)
        self._ratio = 0.0
        self._color = QColor(56, 189, 248)
        self._marker_ratio = marker_ratio

    def set_state(self, ratio: float, color_hex: str) -> None:
        self._ratio = float(np.clip(ratio, 0.0, 1.0))
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(BAR_TRACK_COLOR)
        painter.drawRoundedRect(0, 0, width, height, 3, 3)

        fill_w = int(round(width * self._ratio))
        if fill_w > 0:
            painter.setBrush(self._color)
            painter.drawRoundedRect(0, 0, fill_w, height, 3, 3)

        if self._marker_ratio is not None:
            mx = int(round(width * self._marker_ratio))
            painter.setPen(QPen(BAR_MARKER_COLOR, 1.5))
            painter.drawLine(mx, 0, mx, height)


class SignalBar(QWidget):
    """Labeled horizontal indicator bar for arterial correlation and ML probability."""

    def __init__(self, label: str, marker_ratio: float | None = None) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        top = QHBoxLayout()
        lbl_name = QLabel(label)
        lbl_name.setStyleSheet("font-size: 11px; color: #94A3B8; font-weight: 600; border: none;")
        self._lbl_val = QLabel("—")
        self._lbl_val.setStyleSheet("font-size: 11px; color: #F1F5F9; font-weight: 700; border: none;")
        top.addWidget(lbl_name)
        top.addStretch()
        top.addWidget(self._lbl_val)

        self._canvas = _BarCanvas(marker_ratio=marker_ratio)
        root.addLayout(top)
        root.addWidget(self._canvas)

    def set_reading(self, text: str, ratio: float, color_hex: str) -> None:
        self._lbl_val.setText(text)
        self._lbl_val.setStyleSheet(
            f"font-size: 11px; color: {color_hex}; font-weight: 700; border: none;"
        )
        self._canvas.set_state(ratio, color_hex)


class CheckPill(QLabel):
    """Compact pass/fail indicator badge for physiological authenticity gates."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self._title = title
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_idle()

    def set_idle(self) -> None:
        self.setText(f"· {self._title}")
        self.setStyleSheet(
            "background-color: #101722; color: #64748B; border: 1px solid #1F2B3D; "
            "border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;"
        )

    def set_passed(self, passed: bool) -> None:
        if passed:
            self.setText(f"✓ {self._title}")
            self.setStyleSheet(
                "background-color: #072219; color: #34D399; border: 1px solid #10B981; "
                "border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;"
            )
        else:
            self.setText(f"✕ {self._title}")
            self.setStyleSheet(
                "background-color: #260C10; color: #FCA5A5; border: 1px solid #EF4444; "
                "border-radius: 6px; padding: 4px 8px; font-size: 10px; font-weight: 700;"
            )


class PulseWaveWidget(QWidget):
    """Clinical-style live Blood Volume Pulse (BVP) waveform oscilloscope."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(MIN_WAVE_HEIGHT)
        self._signal = np.zeros(WAVE_DISPLAY_POINTS, dtype=np.float32)
        self._state = WaveState.CALIBRATING

    @property
    def state(self) -> WaveState:
        return self._state

    def update_wave(
        self, wave_data: np.ndarray | None, state: WaveState = WaveState.CALIBRATING
    ) -> None:
        if wave_data is None or len(wave_data) == 0:
            return
        clean = np.nan_to_num(
            np.asarray(wave_data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        if len(clean) >= WAVE_DISPLAY_POINTS:
            self._signal = clean[-WAVE_DISPLAY_POINTS:]
        else:
            pad = np.zeros(WAVE_DISPLAY_POINTS - len(clean), dtype=np.float32)
            self._signal = np.concatenate([pad, clean])
        self._state = state
        self.update()

    def _build_polyline_points(self, width: int, height: int) -> list[QPointF]:
        peak = max(MIN_PEAK_AMPLITUDE, float(np.max(np.abs(self._signal))))
        normalized = self._signal / peak
        mid_y = height / 2.0
        amp_px = height * VERTICAL_AMPLITUDE_RATIO
        last_idx = max(1, len(normalized) - 1)
        return [
            QPointF((idx / last_idx) * width, mid_y - float(val) * amp_px)
            for idx, val in enumerate(normalized)
        ]

    @staticmethod
    def _draw_grid(painter: QPainter, width: int, height: int) -> None:
        painter.fillRect(0, 0, width, height, WAVE_BG_COLOR)
        painter.setPen(QPen(WAVE_MINOR_GRID, 1))
        for col in range(1, 8):
            x = int(width * col / 8)
            painter.drawLine(x, 0, x, height)
        painter.setPen(QPen(WAVE_MAJOR_GRID, 1, Qt.PenStyle.DashLine))
        for grid_y in (height // 4, height // 2, 3 * height // 4):
            painter.drawLine(0, grid_y, width, grid_y)

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()

        self._draw_grid(painter, width, height)
        points = self._build_polyline_points(width, height)
        line_color, fill_color = WAVE_PALETTES[self._state]

        gradient = QLinearGradient(0, 0, 0, height)
        gradient.setColorAt(0.0, fill_color)
        gradient.setColorAt(1.0, WAVE_BG_TRANSPARENT)
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPointF(0, height // 2), *points, QPointF(width, height // 2))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(line_color, 2.2))
        painter.drawPolyline(*points)
