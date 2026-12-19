import math

import numpy as np
from scipy.signal import find_peaks, welch

from pacemaker.core.rppg import MAX_HEART_HZ, MIN_HEART_HZ

# The 10 numerical biometric features expected by the trained scikit-learn classifier
FEATURE_COLS = [
    "coherence",
    "c_fl",
    "c_fr",
    "c_lr",
    "snr_db",
    "peak_ratio",
    "entropy",
    "bpm_dev",
    "crest",
    "zcr",
]

CORRELATION_STD_FLOOR = 1e-6
MIN_PULSE_SAMPLES = 4
MAX_WELCH_SEGMENT = 128
MIN_FFT_POINTS = 256
PEAK_BANDWIDTH_HZ = 0.15
MIN_BEAT_INTERVAL_SEC = 0.40  # Caps time-domain peak counting at 150 BPM
PEAK_PROMINENCE_STD_SCALE = 0.35
BPM_AGREEMENT_TOLERANCE = 18.0
RESTING_HEART_RATE_BPM = 75.0
EMPTY_SNR_DB = -10.0
POWER_EPSILON = 1e-8
LOG_EPSILON = 1e-12


def _safe_corr(wave_a: np.ndarray, wave_b: np.ndarray) -> float:
    """Compute Pearson correlation between two waves safely (returns 0.0 if either wave is flat)."""
    if len(wave_a) < 2 or len(wave_b) < 2:
        return 0.0
    if np.std(wave_a) <= CORRELATION_STD_FLOOR or np.std(wave_b) <= CORRELATION_STD_FLOOR:
        return 0.0
    return float(np.corrcoef(wave_a, wave_b)[0, 1])


def _empty_features(pulse_wave: np.ndarray) -> dict[str, float | np.ndarray]:
    """Return safe default feature values when no valid cardiac spectrum can be measured."""
    empty: dict[str, float | np.ndarray] = {col: 0.0 for col in FEATURE_COLS}
    empty.update({
        "snr_db": EMPTY_SNR_DB,
        "entropy": 1.0,
        "bpm": 0.0,
        "prominence": 1.0,
        "time_freq_agreement": 0.0,
        "pulse_wave": pulse_wave,
    })
    return empty


def _compute_spatial_coherence(
    forehead: np.ndarray, left_cheek: np.ndarray, right_cheek: np.ndarray
) -> dict[str, float]:
    """Measure how synchronously the cheeks pulse with the midline forehead bone."""
    c_fl = _safe_corr(forehead, left_cheek)
    c_fr = _safe_corr(forehead, right_cheek)
    c_lr = _safe_corr(left_cheek, right_cheek)
    return {
        "coherence": (c_fl + c_fr) / 2.0,
        "c_fl": c_fl,
        "c_fr": c_fr,
        "c_lr": c_lr,
    }


def _compute_spectral_metrics(pulse_wave: np.ndarray, fps: float) -> dict[str, float] | None:
    """Estimate BPM, prominence, SNR, and spectral entropy via Welch power spectral density."""
    seg_len = min(len(pulse_wave), MAX_WELCH_SEGMENT)
    nfft = max(MIN_FFT_POINTS, seg_len * 2)
    freqs, psd = welch(pulse_wave, fs=fps, nperseg=seg_len, nfft=nfft)

    cardiac_band = (freqs >= MIN_HEART_HZ) & (freqs <= MAX_HEART_HZ)
    if not cardiac_band.any():
        return None

    band_freqs = freqs[cardiac_band]
    band_psd = psd[cardiac_band]
    band_power = float(np.sum(band_psd))
    if not math.isfinite(band_power) or band_power <= LOG_EPSILON:
        return None

    peak_freq = float(band_freqs[np.argmax(band_psd)])
    bpm = round(peak_freq * 60.0, 1)

    prominence = float(np.max(band_psd) / (np.median(band_psd) + LOG_EPSILON))

    near_peak = cardiac_band & (np.abs(freqs - peak_freq) <= PEAK_BANDWIDTH_HZ)
    raw_signal_power = float(np.sum(psd[near_peak]))
    signal_power = max(raw_signal_power, LOG_EPSILON)
    noise_power = float(np.sum(psd[cardiac_band & ~near_peak])) + POWER_EPSILON
    snr_db = float(10.0 * np.log10(signal_power / noise_power))

    total_power = band_power + POWER_EPSILON
    peak_ratio = raw_signal_power / total_power

    norm_psd = band_psd / total_power
    if len(norm_psd) <= 1:
        entropy = 0.0
    else:
        entropy = float(-np.sum(norm_psd * np.log(norm_psd + LOG_EPSILON)) / np.log(len(norm_psd)))

    return {
        "bpm": bpm,
        "prominence": prominence,
        "snr_db": snr_db,
        "peak_ratio": peak_ratio,
        "entropy": entropy,
    }


def _compute_time_freq_agreement(pulse_wave: np.ndarray, fft_bpm: float, fps: float) -> float:
    """Check whether time-domain systolic wave peak spacing agrees with FFT heart rate."""
    min_peak_gap = max(2, int(fps * MIN_BEAT_INTERVAL_SEC))
    min_prominence = float(np.std(pulse_wave) * PEAK_PROMINENCE_STD_SCALE)
    peaks, _ = find_peaks(pulse_wave, distance=min_peak_gap, prominence=min_prominence)
    if len(peaks) <= 1:
        return 0.0

    peak_bpm = 60.0 * fps / float(np.mean(np.diff(peaks)))
    agreement = 1.0 - abs(fft_bpm - peak_bpm) / BPM_AGREEMENT_TOLERANCE
    return round(max(0.0, min(1.0, agreement)), 3)


def _compute_waveform_shape(
    pulse_wave: np.ndarray, bpm: float, fps: float
) -> dict[str, float]:
    """Compute crest factor, FPS-invariant zero-crossing rate (Hz), and resting BPM deviation."""
    rms = float(np.sqrt(np.mean(pulse_wave ** 2)) + POWER_EPSILON)
    crest = float(np.max(np.abs(pulse_wave)) / rms)
    centered = pulse_wave - np.mean(pulse_wave)
    zero_crossings = float(np.sum(np.diff(np.sign(centered)) != 0))
    zcr_hz = (zero_crossings * fps) / len(pulse_wave)
    return {
        "bpm_dev": abs(bpm - RESTING_HEART_RATE_BPM),
        "crest": crest,
        "zcr": zcr_hz,
    }


def extract_features(
    filtered_signals: dict[str, np.ndarray], fps: float
) -> dict[str, float | np.ndarray]:
    """Measure cardiovascular synchrony, heart rate, and signal quality from facial pulse waves."""
    forehead = np.asarray(filtered_signals["forehead"], dtype=np.float64)
    left_cheek = np.asarray(filtered_signals["left_cheek"], dtype=np.float64)
    right_cheek = np.asarray(filtered_signals["right_cheek"], dtype=np.float64)
    pulse_wave = (forehead + left_cheek + right_cheek) / 3.0

    if (
        not math.isfinite(fps)
        or fps <= 0
        or len(pulse_wave) < MIN_PULSE_SAMPLES
        or not np.all(np.isfinite(pulse_wave))
    ):
        return _empty_features(pulse_wave)

    spectral = _compute_spectral_metrics(pulse_wave, fps)
    if spectral is None:
        return _empty_features(pulse_wave)

    spatial = _compute_spatial_coherence(forehead, left_cheek, right_cheek)
    bpm = spectral["bpm"]
    agreement = _compute_time_freq_agreement(pulse_wave, bpm, fps)
    shape = _compute_waveform_shape(pulse_wave, bpm, fps)

    return {
        **spatial,
        **spectral,
        **shape,
        "time_freq_agreement": agreement,
        "pulse_wave": pulse_wave,
    }
