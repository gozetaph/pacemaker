import collections
import math
import time

import numpy as np
from scipy.signal import butter, filtfilt, lfilter, lfilter_zi

# Normal human resting-to-active heart rate band: 0.75 Hz (45 BPM) to 2.40 Hz (144 BPM)
MIN_HEART_HZ = 0.75
MAX_HEART_HZ = 2.40

DEFAULT_FPS = 30.0
MIN_VALID_FPS = 5.0
MAX_VALID_FPS = 120.0
# 8s captures ~10 heartbeats (~2.5x wider real-vs-fake separation than 5s)
WINDOW_SECONDS = 8.0
MIN_FILTER_SAMPLES = 30
RGB_CHANNELS = 3

MIN_NYQUIST_RATIO = 1e-4
MAX_LOW_NYQUIST_RATIO = 0.90
MAX_HIGH_NYQUIST_RATIO = 0.95
MIN_BAND_GAP_RATIO = 1e-3

LIVE_FILTER_ORDER = 2
BATCH_FILTER_ORDER = 3
FPS_REBUILD_THRESHOLD = 2.0
MIN_FPS_INTERVALS = 3
EPSILON = 1e-8


def sanitize_fps(raw_fps: float | None) -> float:
    """Return raw_fps if finite and within [MIN_VALID_FPS, MAX_VALID_FPS], else DEFAULT_FPS."""
    if raw_fps is None or not math.isfinite(raw_fps):
        return DEFAULT_FPS
    if MIN_VALID_FPS <= raw_fps <= MAX_VALID_FPS:
        return float(raw_fps)
    return DEFAULT_FPS


def _bandpass_coeffs(fps: float, order: int = BATCH_FILTER_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """Build Butterworth bandpass coefficients safely clamped to the camera's Nyquist limit."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    nyquist = 0.5 * fps
    low = max(MIN_NYQUIST_RATIO, min(MIN_HEART_HZ / nyquist, MAX_LOW_NYQUIST_RATIO))
    high = max(low + MIN_BAND_GAP_RATIO, min(MAX_HEART_HZ / nyquist, MAX_HIGH_NYQUIST_RATIO))
    return butter(order, [low, high], btype="band")


def _normalize_std(wave: np.ndarray) -> np.ndarray:
    """Scale a 1D signal to unit standard deviation without dividing by zero."""
    return wave / (np.std(wave) + EPSILON)


def _pos_projection(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) projection (Wang et al., 2017) cancelling ambient light shifts."""
    s1 = green - blue
    s2 = -2.0 * red + green + blue
    return s1 + (np.std(s1) / (np.std(s2) + EPSILON)) * s2


def _chrom_projection(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """Chrominance (CHROM) projection (de Haan & Jeanne, 2013) cancelling specular motion glare."""
    xs = 3.0 * red - 2.0 * green
    ys = 1.5 * red + green - 1.5 * blue
    return xs - (np.std(xs) / (np.std(ys) + EPSILON)) * ys


class FpsTracker:
    """Measures actual wall-clock camera FPS because indoor auto-exposure often drops below 30 FPS."""

    def __init__(self, window_size: int = 30) -> None:
        self._last_time = time.perf_counter()
        self._intervals: collections.deque[float] = collections.deque(maxlen=window_size)

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            self._intervals.append(dt)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._intervals) >= MIN_FPS_INTERVALS:
            avg_dt = sum(self._intervals) / len(self._intervals)
            return float(1.0 / avg_dt)
        return DEFAULT_FPS


class LiveDigitalFilter:
    """Causal streaming IIR filter updating the live UI pulse waveform one frame at a time."""

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        self.fps = sanitize_fps(fps)
        self._reset_coeffs()

    def _reset_coeffs(self) -> None:
        self.b, self.a = _bandpass_coeffs(self.fps, order=LIVE_FILTER_ORDER)
        self.state = lfilter_zi(self.b, self.a) * 0.0

    def update_fps(self, fps: float) -> None:
        if (
            math.isfinite(fps)
            and (MIN_VALID_FPS <= fps <= MAX_VALID_FPS)
            and abs(fps - self.fps) > FPS_REBUILD_THRESHOLD
        ):
            self.fps = float(fps)
            self._reset_coeffs()

    def process(self, sample: float) -> float:
        filtered, self.state = lfilter(self.b, self.a, [sample], zi=self.state)
        return float(filtered[0])


def bandpass_filter(signal_1d: np.ndarray | list[float], fps: float = DEFAULT_FPS) -> np.ndarray:
    """Zero-phase bandpass filter keeping only human heart-rate frequencies (45-144 BPM)."""
    sig = np.asarray(signal_1d, dtype=np.float64)
    if len(sig) < MIN_FILTER_SAMPLES:
        return np.zeros(len(sig), dtype=np.float64)
    b, a = _bandpass_coeffs(fps, order=BATCH_FILTER_ORDER)
    return filtfilt(b, a, sig)


def extract_pos_chrom(
    rgb_series: np.ndarray | list[np.ndarray], fps: float = DEFAULT_FPS
) -> np.ndarray:
    """Convert raw [R, G, B] skin color history into a clean Blood Volume Pulse (BVP) wave."""
    rgb = np.asarray(rgb_series, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != RGB_CHANNELS or len(rgb) < MIN_FILTER_SAMPLES:
        return np.zeros(len(rgb), dtype=np.float64)

    # Divide by temporal mean color to cancel static skin tone and baseline brightness
    norm = rgb / (np.mean(rgb, axis=0) + EPSILON)
    red, green, blue = norm[:, 0], norm[:, 1], norm[:, 2]

    pos = _pos_projection(red, green, blue)
    chrom = _chrom_projection(red, green, blue)
    fused = _normalize_std(pos) + _normalize_std(chrom)
    return bandpass_filter(fused, fps)


def resample_uniform(
    timestamps: list[float],
    raw_signals: dict[str, list[np.ndarray]],
    target_fps: float = DEFAULT_FPS,
) -> tuple[dict[str, np.ndarray], float]:
    """Interpolate unevenly spaced RGB histories onto a uniform grid to improve filter/FFT SNR."""
    t_arr = np.asarray(timestamps, dtype=np.float64)
    duration = float(t_arr[-1] - t_arr[0]) if len(t_arr) > 1 else 0.0
    if len(t_arr) < 2 or not math.isfinite(duration) or duration <= 0.0:
        return {k: np.asarray(v, dtype=np.float64) for k, v in raw_signals.items()}, DEFAULT_FPS

    sample_count = max(MIN_FILTER_SAMPLES, int(round(duration * target_fps)) + 1)
    uniform_t = np.linspace(t_arr[0], t_arr[-1], sample_count)
    uniform_fps = (sample_count - 1) / duration

    resampled: dict[str, np.ndarray] = {}
    for region, values in raw_signals.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 2:
            resampled[region] = np.column_stack(
                [np.interp(uniform_t, t_arr, arr[:, ch]) for ch in range(arr.shape[1])]
            )
        else:
            resampled[region] = np.interp(uniform_t, t_arr, arr)
    return resampled, uniform_fps


def process_signals(
    raw_signals: dict[str, list | np.ndarray], fps: float
) -> dict[str, np.ndarray]:
    """Extract clean pulse waves for each facial region (supports 2D RGB histories or 1D waveforms)."""
    filtered: dict[str, np.ndarray] = {}
    for region, values in raw_signals.items():
        arr = np.asarray(values)
        if arr.ndim == 2 and arr.shape[-1] == RGB_CHANNELS:
            filtered[region] = extract_pos_chrom(arr, fps)
        else:
            filtered[region] = bandpass_filter(arr, fps)
    return filtered
