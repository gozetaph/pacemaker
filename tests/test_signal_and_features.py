import math
from unittest import TestCase, main
from unittest.mock import patch
import warnings

import numpy as np

from pacemaker.core.features import EMPTY_SNR_DB, FEATURE_COLS, _safe_corr, extract_features
from pacemaker.core.rppg import (
    DEFAULT_FPS,
    FpsTracker,
    LiveDigitalFilter,
    bandpass_filter,
    extract_pos_chrom,
    process_signals,
    resample_uniform,
    sanitize_fps,
)


def _sine_pulse(freq_hz: float = 1.2, seconds: float = 5.0, fps: float = 30.0) -> np.ndarray:
    t = np.arange(int(seconds * fps), dtype=np.float64) / fps
    return np.sin(2.0 * np.pi * freq_hz * t)


class TestRppgSignalProcessing(TestCase):
    def test_sanitize_fps_preserves_valid_frame_rate(self) -> None:
        self.assertEqual(sanitize_fps(24.0), 24.0)

    def test_sanitize_fps_replaces_non_finite_or_out_of_range_values(self) -> None:
        invalid_values = (None, 0.0, -15.0, 2.0, 90000.0, float("nan"), float("inf"))
        self.assertTrue(all(sanitize_fps(v) == DEFAULT_FPS for v in invalid_values))

    def test_bandpass_returns_empty_array_for_empty_input(self) -> None:
        self.assertEqual(len(bandpass_filter([], fps=30.0)), 0)

    def test_bandpass_returns_zeros_below_minimum_sample_count(self) -> None:
        result = bandpass_filter(np.ones(29), fps=30.0)
        self.assertTrue(np.all(result == 0.0))

    def test_bandpass_accepts_exact_minimum_sample_boundary(self) -> None:
        pulse = _sine_pulse(freq_hz=1.2, seconds=1.0, fps=30.0)
        self.assertEqual(len(bandpass_filter(pulse, fps=30.0)), 30)

    def test_bandpass_raises_for_zero_fps(self) -> None:
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(40), fps=0.0)

    def test_bandpass_raises_for_negative_fps(self) -> None:
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(40), fps=-15.0)

    def test_bandpass_raises_for_nan_fps(self) -> None:
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(40), fps=float("nan"))

    def test_bandpass_raises_for_infinite_fps(self) -> None:
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(40), fps=float("inf"))

    def test_bandpass_preserves_cardiac_frequency_and_attenuates_high_noise(self) -> None:
        t = np.arange(180, dtype=np.float64) / 30.0
        cardiac = np.sin(2.0 * np.pi * 1.2 * t)
        high_freq_noise = 0.8 * np.sin(2.0 * np.pi * 8.0 * t)
        filtered = bandpass_filter(cardiac + high_freq_noise, fps=30.0)
        corr = float(np.corrcoef(cardiac[30:-30], filtered[30:-30])[0, 1])
        self.assertGreater(corr, 0.90)

    def test_bandpass_preserves_resting_60bpm_pulse_at_high_240fps(self) -> None:
        cardiac_60bpm = _sine_pulse(freq_hz=1.0, seconds=5.0, fps=240.0)
        filtered = bandpass_filter(cardiac_60bpm, fps=240.0)
        corr = float(np.corrcoef(cardiac_60bpm[120:-120], filtered[120:-120])[0, 1])
        self.assertGreater(corr, 0.95)

    def test_bandpass_stays_stable_at_low_webcam_fps(self) -> None:
        low_fps_pulse = _sine_pulse(freq_hz=1.1, seconds=6.0, fps=7.0)
        self.assertTrue(np.all(np.isfinite(bandpass_filter(low_fps_pulse, fps=7.0))))

    def test_extract_pos_chrom_returns_zeros_below_minimum_samples(self) -> None:
        short_rgb = np.ones((15, 3), dtype=np.float32) * 128.0
        self.assertTrue(np.all(extract_pos_chrom(short_rgb, fps=30.0) == 0.0))

    def test_extract_pos_chrom_returns_zeros_for_malformed_channel_shape(self) -> None:
        bad_rgb = np.ones((40, 2), dtype=np.float32)
        self.assertTrue(np.all(extract_pos_chrom(bad_rgb, fps=30.0) == 0.0))

    def test_process_signals_handles_both_rgb_matrices_and_1d_waves(self) -> None:
        pulse = _sine_pulse(freq_hz=1.25, seconds=5.0, fps=30.0)
        rgb = np.column_stack([150.0 + 0.5 * pulse, 120.0 + 1.5 * pulse, 100.0 + 0.3 * pulse])
        processed = process_signals({"forehead": rgb, "left_cheek": pulse}, fps=30.0)
        self.assertEqual((processed["forehead"].shape, processed["left_cheek"].shape), ((150,), (150,)))

    def test_fps_tracker_returns_default_before_enough_intervals(self) -> None:
        self.assertEqual(FpsTracker().fps, DEFAULT_FPS)

    def test_fps_tracker_measures_actual_rate_from_frame_intervals(self) -> None:
        with patch("pacemaker.core.rppg.time.perf_counter", side_effect=[0.0, 0.1, 0.2, 0.3]):
            tracker = FpsTracker()
            for _ in range(3):
                measured = tracker.tick()
        self.assertAlmostEqual(measured, 10.0, places=3)

    def test_live_digital_filter_ignores_invalid_infinite_or_tiny_fps_changes(self) -> None:
        live = LiveDigitalFilter(fps=30.0)
        for ignored_fps in (3.0, 31.0, 500.0, float("nan"), float("inf")):
            live.update_fps(ignored_fps)
        self.assertEqual(live.fps, 30.0)

    def test_live_digital_filter_updates_on_large_valid_fps_drop(self) -> None:
        live = LiveDigitalFilter(fps=30.0)
        live.update_fps(9.0)
        self.assertEqual(live.fps, 9.0)

    def test_live_digital_filter_streams_finite_samples(self) -> None:
        live = LiveDigitalFilter(fps=30.0)
        samples = [live.process(float(val)) for val in _sine_pulse(seconds=2.0)]
        self.assertTrue(all(math.isfinite(val) for val in samples))


class TestBiometricFeatureExtraction(TestCase):
    def test_safe_corr_returns_zero_for_flat_signal(self) -> None:
        self.assertEqual(_safe_corr(np.ones(60), _sine_pulse(seconds=2.0)), 0.0)

    def test_safe_corr_returns_zero_for_single_sample(self) -> None:
        self.assertEqual(_safe_corr(np.array([1.0]), np.array([2.0])), 0.0)

    def test_extract_features_handles_empty_signals_safely(self) -> None:
        empty = np.array([], dtype=np.float64)
        feats = extract_features(
            {"forehead": empty, "left_cheek": empty, "right_cheek": empty}, fps=30.0
        )
        self.assertEqual(feats["bpm"], 0.0)

    def test_extract_features_handles_zero_and_flat_signals_without_inf_or_warnings(self) -> None:
        flat = np.zeros(60, dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            feats = extract_features(
                {"forehead": flat, "left_cheek": flat, "right_cheek": flat}, fps=30.0
            )
        self.assertEqual((feats["snr_db"], len(caught)), (EMPTY_SNR_DB, 0))

    def test_extract_features_handles_non_positive_or_nan_fps_safely(self) -> None:
        wave = _sine_pulse()
        feats_zero = extract_features(
            {"forehead": wave, "left_cheek": wave, "right_cheek": wave}, fps=0.0
        )
        feats_nan = extract_features(
            {"forehead": wave, "left_cheek": wave, "right_cheek": wave}, fps=float("nan")
        )
        self.assertEqual((feats_zero["snr_db"], feats_nan["snr_db"]), (EMPTY_SNR_DB, EMPTY_SNR_DB))

    def test_extract_features_estimates_heart_rate_accurately(self) -> None:
        wave = _sine_pulse(freq_hz=1.2, seconds=5.0, fps=30.0)
        feats = extract_features(
            {"forehead": wave, "left_cheek": wave, "right_cheek": wave}, fps=30.0
        )
        self.assertAlmostEqual(float(feats["bpm"]), 72.0, delta=3.0)

    def test_extract_features_measures_high_coherence_for_synchronous_waves(self) -> None:
        wave = _sine_pulse(freq_hz=1.2, seconds=5.0, fps=30.0)
        feats = extract_features(
            {"forehead": wave, "left_cheek": wave, "right_cheek": wave}, fps=30.0
        )
        self.assertGreater(float(feats["coherence"]), 0.99)

    def test_extract_features_produces_finite_feature_columns_for_valid_pulse(self) -> None:
        wave = _sine_pulse(freq_hz=1.2, seconds=5.0, fps=30.0)
        feats = extract_features(
            {"forehead": wave, "left_cheek": wave, "right_cheek": wave}, fps=30.0
        )
        self.assertTrue(all(math.isfinite(float(feats[col])) for col in FEATURE_COLS))

    def test_extract_features_produces_finite_entropy_even_with_coarse_spectrum(self) -> None:
        short_wave = np.sin(np.linspace(0.0, 6.0, 6))
        feats = extract_features(
            {"forehead": short_wave, "left_cheek": short_wave, "right_cheek": short_wave},
            fps=200.0,
        )
        self.assertTrue(math.isfinite(float(feats["entropy"])))

    def test_resample_uniform_interpolates_irregular_timestamps_to_30hz_grid(self) -> None:
        timestamps = list(np.linspace(0.0, 5.0, 50))
        rgb = [np.array([100.0 + i, 120.0 + i, 90.0 + i]) for i in range(50)]
        resampled, uniform_fps = resample_uniform(timestamps, {"forehead": rgb}, target_fps=30.0)
        self.assertEqual((resampled["forehead"].shape, round(uniform_fps)), ((151, 3), 30))

    def test_resample_uniform_handles_short_or_degenerate_timestamps(self) -> None:
        resampled, uniform_fps = resample_uniform([1.0], {"forehead": [np.array([1.0, 2.0, 3.0])]})
        self.assertEqual((resampled["forehead"].shape, uniform_fps), ((1, 3), DEFAULT_FPS))


if __name__ == "__main__":
    main()
