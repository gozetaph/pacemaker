import numpy as np
from scipy.signal import welch, find_peaks


def extract_features(filtered_signals: dict, fps: float) -> dict:
    bvp_fh = filtered_signals["forehead"]
    bvp_lc = filtered_signals["left_cheek"]
    bvp_rc = filtered_signals["right_cheek"]

    # 1. Forehead-Anchored Spatial Coherence
    # The forehead rests on the rigid frontal bone on the facial midline, serving as the master anchor.
    # Forehead-to-left and forehead-to-right correlation preserves pulse coherence while eliminating
    # the anti-phase shadow distortion caused by head yaw between opposite cheeks.
    c_fl = float(np.corrcoef(bvp_fh, bvp_lc)[0, 1]) if np.std(bvp_fh) > 1e-6 and np.std(bvp_lc) > 1e-6 else 0.0
    c_fr = float(np.corrcoef(bvp_fh, bvp_rc)[0, 1]) if np.std(bvp_fh) > 1e-6 and np.std(bvp_rc) > 1e-6 else 0.0
    c_lr = float(np.corrcoef(bvp_lc, bvp_rc)[0, 1]) if np.std(bvp_lc) > 1e-6 and np.std(bvp_rc) > 1e-6 else 0.0
    coherence = float((c_fl + c_fr) / 2.0)

    # 2. Combined BVP signal
    combo = (bvp_fh + bvp_lc + bvp_rc) / 3.0
    nperseg = min(len(combo), 128)
    nfft = max(256, nperseg * 2)
    freqs, psd = welch(combo, fs=fps, nperseg=nperseg, nfft=nfft)

    cardiac_mask = (freqs >= 0.75) & (freqs <= 2.4)  # 45 to 144 BPM
    if not cardiac_mask.any():
        return {
            "coherence": 0.0, "c_fl": 0.0, "c_fr": 0.0, "c_lr": 0.0,
            "snr_db": -10.0, "peak_ratio": 0.0, "entropy": 1.0,
            "bpm": 0.0, "prominence": 1.0, "peak_bpm": 0.0,
            "delta_bpm": 99.0, "time_freq_agreement": 0.0,
            "pulse_wave": combo
        }

    cardiac_freqs = freqs[cardiac_mask]
    cardiac_psd = psd[cardiac_mask]

    peak_idx = int(np.argmax(cardiac_psd))
    peak_f = float(cardiac_freqs[peak_idx])
    bpm = round(peak_f * 60.0, 1)

    peak_power = float(np.max(cardiac_psd))
    median_power = float(np.median(cardiac_psd)) + 1e-12
    prominence = float(peak_power / median_power)

    signal_mask = cardiac_mask & (np.abs(freqs - peak_f) <= 0.15)
    sig_power = float(np.sum(psd[signal_mask]))
    noise_power = float(np.sum(psd[cardiac_mask & ~signal_mask])) + 1e-8
    snr_db = float(10.0 * np.log10(sig_power / noise_power))

    total_cardiac_power = float(np.sum(cardiac_psd)) + 1e-8
    peak_ratio = float(sig_power / total_cardiac_power)

    norm_psd = cardiac_psd / total_cardiac_power
    entropy = float(-np.sum(norm_psd * np.log(norm_psd + 1e-12)) / np.log(len(norm_psd)))

    # 3. Time-Domain Peak-to-Peak Inter-Beat Intervals (yarppg PeakBasedHrCalculator concept)
    min_dist = max(2, int(fps * 0.40))  # Max 150 BPM
    peaks, _ = find_peaks(combo, distance=min_dist, prominence=float(np.std(combo) * 0.35))
    if len(peaks) > 1:
        peak_diffs = np.diff(peaks)
        peak_bpm = float(round(60.0 * fps / float(np.mean(peak_diffs)), 1))
        delta_bpm = float(abs(bpm - peak_bpm))
        time_freq_agreement = float(max(0.0, min(1.0, 1.0 - (delta_bpm / 18.0))))
    else:
        peak_bpm = 0.0
        delta_bpm = 99.0
        time_freq_agreement = 0.0

    # 4. Waveform Morphometrics (Crest factor, Zero-Crossing Rate, Resting BPM deviation)
    rms = float(np.sqrt(np.mean(combo ** 2)) + 1e-8)
    crest = float(np.max(np.abs(combo)) / rms)
    zero_centered = combo - np.mean(combo)
    zcr = float(np.sum(np.diff(np.sign(zero_centered)) != 0) / len(combo))
    bpm_dev = float(abs(bpm - 75.0))

    return {
        "coherence": coherence,
        "c_fl": c_fl,
        "c_fr": c_fr,
        "c_lr": c_lr,
        "snr_db": snr_db,
        "peak_ratio": peak_ratio,
        "entropy": entropy,
        "bpm": bpm,
        "bpm_dev": bpm_dev,
        "crest": crest,
        "zcr": zcr,
        "prominence": prominence,
        "peak_bpm": peak_bpm,
        "delta_bpm": round(delta_bpm, 1),
        "time_freq_agreement": round(time_freq_agreement, 3),
        "pulse_wave": combo
    }
