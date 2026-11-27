import collections
import time
import numpy as np
import scipy.signal
from scipy.signal import butter, filtfilt


class FpsTracker:
    """Sliding-window frame rate tracker adapted from yarppg.helpers.FpsTracker.
    Uses time.perf_counter() for sub-millisecond inter-frame interval tracking.
    """

    def __init__(self, maxlen: int = 30):
        self.last_update = time.perf_counter()
        self.dts = collections.deque(maxlen=maxlen)

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self.last_update
        self.last_update = now
        if dt > 0:
            self.dts.append(dt)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self.dts) >= 3:
            return float(1.0 / (sum(self.dts) / len(self.dts)))
        return 30.0


class LiveDigitalFilter:
    """Causal real-time IIR streaming filter adapted from yarppg.digital_filter.
    Processes live blood volume pulse samples frame-by-frame without buffer lag.
    """

    def __init__(self, fps: float = 30.0, low_hz: float = 0.75, high_hz: float = 2.4):
        self.fps = fps
        self.low_hz = low_hz
        self.high_hz = high_hz
        self._init_filter()

    def _init_filter(self):
        nyquist = 0.5 * self.fps
        low = max(0.01, min(self.low_hz / nyquist, 0.90))
        high = max(low + 0.05, min(self.high_hz / nyquist, 0.95))
        self.b, self.a = scipy.signal.butter(2, [low, high], btype="band")
        self.zi = scipy.signal.lfilter_zi(self.b, self.a) * 0.0

    def update_fps(self, fps: float):
        if abs(fps - self.fps) > 2.0 and fps >= 5.0:
            self.fps = fps
            self._init_filter()

    def process(self, val: float) -> float:
        y, self.zi = scipy.signal.lfilter(self.b, self.a, [val], zi=self.zi)
        return float(y[0])

    def reset(self):
        self.zi = scipy.signal.lfilter_zi(self.b, self.a) * 0.0


def extract_pos_chrom(rgb_series: list, fps: float = 30.0) -> np.ndarray:
    rgb = np.array(rgb_series, dtype=np.float64)
    if len(rgb) < 30:
        return np.zeros(len(rgb))

    # 1. Temporal Normalization
    mean_rgb = np.mean(rgb, axis=0) + 1e-8
    norm = rgb / mean_rgb

    # 2. Plane Orthogonal to Skin (POS, Wang et al. 2017)
    # Projects RGB onto the plane orthogonal to skin reflection vector
    s1 = norm[:, 1] - norm[:, 2]  # Green - Blue
    s2 = -2.0 * norm[:, 0] + norm[:, 1] + norm[:, 2]  # -2*Red + Green + Blue
    alpha_pos = np.std(s1) / (np.std(s2) + 1e-8)
    pos = s1 + alpha_pos * s2

    # 3. Chrominance Subspace (CHROM, de Haan & Jeanne 2013)
    # Eliminates specular reflection under motion
    xs = 3.0 * norm[:, 0] - 2.0 * norm[:, 1]
    ys = 1.5 * norm[:, 0] + 1.0 * norm[:, 1] - 1.5 * norm[:, 2]
    alpha_chrom = np.std(xs) / (np.std(ys) + 1e-8)
    chrom = xs - alpha_chrom * ys

    # 4. Signal Fusion (POS + CHROM for maximal SNR across varied skin tones)
    pos_std = np.std(pos) + 1e-8
    chrom_std = np.std(chrom) + 1e-8
    fused = (pos / pos_std) + (chrom / chrom_std)

    # 5. Zero-phase Butterworth Bandpass Filter (0.75 to 2.4 Hz = 45 to 144 BPM)
    nyquist = 0.5 * fps
    low_cut = max(0.01, min(0.75 / nyquist, 0.90))
    high_cut = max(low_cut + 0.05, min(2.4 / nyquist, 0.95))
    b, a = butter(3, [low_cut, high_cut], btype="band")
    return filtfilt(b, a, fused)


def filter_bvp_signal(bvp_1d: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Zero-phase Butterworth Bandpass Filter (0.75 to 2.4 Hz = 45 to 144 BPM) for 1D BVP signals."""
    bvp = np.asarray(bvp_1d, dtype=np.float64)
    if len(bvp) < 30:
        return np.zeros(len(bvp))
    nyquist = 0.5 * fps
    low_cut = max(0.01, min(0.75 / nyquist, 0.90))
    high_cut = max(low_cut + 0.05, min(2.4 / nyquist, 0.95))
    b, a = butter(3, [low_cut, high_cut], btype="band")
    return filtfilt(b, a, bvp)


def process_signals(raw_signals: dict, fps: float) -> dict:
    filtered = {}
    for k, v in raw_signals.items():
        arr = np.asarray(v)
        if arr.ndim == 2 and arr.shape[-1] == 3:
            filtered[k] = extract_pos_chrom(arr, fps)
        else:
            filtered[k] = filter_bvp_signal(arr, fps)
    return filtered
