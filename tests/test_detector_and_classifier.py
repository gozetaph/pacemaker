import contextlib
import io
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

import cv2
import numpy as np

from pacemaker import DATA_DIR
from pacemaker.core.classifier import DeepfakeClassifier
from pacemaker.core.detector import ROI_REGIONS, FaceTracker, _clamp_box, empty_roi_buffers
from pacemaker.core.features import FEATURE_COLS, extract_features
from pacemaker.train import (
    LABEL_FAKE,
    LABEL_REAL,
    TrainingConfig,
    _download_if_missing,
    _fetch_or_load_ubfc_pulses,
    _load_csv_instances,
    collect_local_videos,
    extract_video_windows,
    train_model,
)
from pacemaker.ui.widgets import WAVE_DISPLAY_POINTS
from pacemaker.ui.worker import PulseWindowBuffer


def _load_sample_face_frame() -> np.ndarray:
    cap = cv2.VideoCapture(str(DATA_DIR / "samples" / "real_human.mp4"))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Missing data/samples/real_human.mp4 test fixture")
    return frame


class TestDetectorGeometryAndSampling(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._face_frame = _load_sample_face_frame()
        cls._tracker = FaceTracker()

    def setUp(self) -> None:
        self._tracker.reset()

    def test_empty_roi_buffers_creates_distinct_lists_for_all_regions(self) -> None:
        buffers = empty_roi_buffers()
        buffers["forehead"].append(np.zeros(3))
        self.assertEqual((tuple(buffers.keys()), len(buffers["left_cheek"])), (ROI_REGIONS, 0))

    def test_clamp_box_keeps_out_of_bounds_coordinates_inside_frame(self) -> None:
        box = _clamp_box(np.array([-10.0, 500.0]), box_size=(40, 30), frame_size=(640, 480))
        self.assertEqual(box, (0, 480, 10, 480))

    def test_clamp_box_prevents_negative_end_coordinate_wraparound(self) -> None:
        box = _clamp_box(np.array([-50.0, -50.0]), box_size=(20, 20), frame_size=(640, 480))
        self.assertEqual(box, (0, 0, 0, 0))

    def test_anatomical_rois_place_forehead_above_eyes_and_cheeks_below(self) -> None:
        right_eye = np.array([260.0, 200.0], dtype=np.float32)
        left_eye = np.array([360.0, 200.0], dtype=np.float32)
        rois = FaceTracker._compute_anatomical_rois(right_eye, left_eye, (640, 480))
        self.assertTrue(
            rois["forehead"][3] < 200 < rois["left_cheek"][1] and rois["right_cheek"][1] > 200
        )

    def test_sample_mean_rgb_converts_bgr_to_rgb_order(self) -> None:
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        frame[:, :] = [10, 50, 200]
        means = FaceTracker._sample_mean_rgb(frame, {"forehead": (0, 0, 10, 10)})
        np.testing.assert_allclose(means["forehead"], [200.0, 50.0, 10.0])

    def test_face_tracker_returns_none_on_empty_frame(self) -> None:
        rois, means = self._tracker.detect_and_extract_rois(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertEqual((rois, means), (None, None))

    def test_face_tracker_rejects_grayscale_2d_frame_without_crashing(self) -> None:
        gray = cv2.cvtColor(self._face_frame, cv2.COLOR_BGR2GRAY)
        rois, means = self._tracker.detect_and_extract_rois(gray)
        self.assertEqual((rois, means), (None, None))

    def test_face_tracker_handles_extreme_aspect_ratio_over_1080p_safely(self) -> None:
        thin_frame = np.zeros((1, 2000, 3), dtype=np.uint8)
        rois, means = self._tracker.detect_and_extract_rois(thin_frame)
        self.assertEqual((rois, means), (None, None))

    def test_face_tracker_extracts_int_boxes_from_real_face_and_bgra_frame(self) -> None:
        bgra = cv2.cvtColor(self._face_frame, cv2.COLOR_BGR2BGRA)
        rois, _ = self._tracker.detect_and_extract_rois(bgra)
        self.assertTrue(
            rois is not None and all(type(coord) is int for coord in rois["forehead"])
        )

    def test_face_tracker_downscales_high_res_frame_and_recovers_rois(self) -> None:
        hd_frame = cv2.resize(self._face_frame, (1440, 810))
        rois, means = self._tracker.detect_and_extract_rois(hd_frame)
        self.assertTrue(rois is not None and means is not None)

    def test_face_tracker_resets_smoothing_after_no_face_frame(self) -> None:
        first = {"forehead": (50, 50, 90, 75), "left_cheek": (60, 90, 85, 115), "right_cheek": (35, 90, 60, 115)}
        reappeared = {"forehead": (450, 300, 490, 325), "left_cheek": (460, 340, 485, 365), "right_cheek": (435, 340, 460, 365)}
        self._tracker._smooth_rois(first)
        self._tracker.detect_and_extract_rois(np.zeros((240, 320, 3), dtype=np.uint8))
        snapped = self._tracker._smooth_rois(reappeared)
        self.assertEqual(snapped["forehead"], reappeared["forehead"])


class TestDeepfakeClassifierDecisions(TestCase):
    def test_classifier_with_trained_model_verifies_real_human_features(self) -> None:
        clf = DeepfakeClassifier()
        res = clf.predict({
            "coherence": 0.75,
            "c_fl": 0.72,
            "c_fr": 0.78,
            "c_lr": 0.80,
            "snr_db": 2.5,
            "peak_ratio": 0.62,
            "entropy": 0.48,
            "bpm_dev": 3.0,
            "crest": 2.1,
            "zcr": 0.10,
            "prominence": 4.5,
            "bpm": 72.0,
            "time_freq_agreement": 0.95,
        })
        self.assertEqual(res["verdict"], "REAL")

    def test_classifier_with_trained_model_handles_zero_signal_and_non_finite_features(self) -> None:
        clf = DeepfakeClassifier()
        flat = np.zeros(30)
        feats = extract_features({"forehead": flat, "left_cheek": flat, "right_cheek": flat}, fps=30.0)
        feats["snr_db"] = float("-inf")
        res = clf.predict(feats)
        self.assertEqual(res["verdict"], "FAKE")

    def test_classifier_without_model_file_uses_heuristic_rules(self) -> None:
        clf = DeepfakeClassifier(model_path=Path("/nonexistent/classifier.joblib"))
        res = clf.predict({
            "coherence": 0.75,
            "c_fl": 0.72,
            "c_fr": 0.78,
            "snr_db": 3.5,
            "prominence": 6.0,
            "bpm": 72.0,
            "time_freq_agreement": 0.95,
        })
        self.assertEqual(res["verdict"], "REAL")

    def test_classifier_allows_single_shadowed_cheek_when_other_cheek_syncs(self) -> None:
        clf = DeepfakeClassifier(model_path=Path("/nonexistent/classifier.joblib"))
        res = clf.predict({
            "coherence": 0.25,
            "c_fl": 0.70,
            "c_fr": -0.20,
            "snr_db": 2.0,
            "prominence": 5.5,
            "bpm": 76.0,
            "time_freq_agreement": 0.85,
        })
        self.assertTrue(res["is_real"])

    def test_classifier_rejects_antiphase_deepfake_with_high_confidence(self) -> None:
        clf = DeepfakeClassifier(model_path=Path("/nonexistent/classifier.joblib"))
        res = clf.predict({
            "coherence": -0.15,
            "c_fl": -0.18,
            "c_fr": -0.12,
            "snr_db": -3.0,
            "prominence": 1.4,
            "bpm": 88.0,
            "time_freq_agreement": 0.0,
        })
        self.assertTrue(res["verdict"] == "FAKE" and res["confidence"] >= 75.0)

    def test_classifier_rejects_non_physiological_heart_rate(self) -> None:
        clf = DeepfakeClassifier(model_path=Path("/nonexistent/classifier.joblib"))
        res = clf.predict({
            "coherence": 0.80,
            "c_fl": 0.80,
            "c_fr": 0.80,
            "snr_db": 4.0,
            "prominence": 6.0,
            "bpm": 190.0,
            "time_freq_agreement": 0.9,
        })
        self.assertEqual(res["verdict"], "FAKE")


class TestWindowBufferAndTrainer(TestCase):
    @staticmethod
    def _sample_rgb() -> dict[str, np.ndarray]:
        return {
            region: np.array([120.0, 140.0, 100.0], dtype=np.float32) for region in ROI_REGIONS
        }

    def test_pulse_window_buffer_trims_duration_to_five_seconds(self) -> None:
        buf = PulseWindowBuffer(window_seconds=5.0)
        rgb = self._sample_rgb()
        for step in range(200):
            buf.append(step * 0.05, rgb, float(step))
        self.assertTrue(buf.is_ready and buf.duration <= 5.10)

    def test_pulse_window_buffer_caps_display_wave_length(self) -> None:
        buf = PulseWindowBuffer(window_seconds=5.0)
        rgb = self._sample_rgb()
        for step in range(200):
            buf.append(step * 0.05, rgb, float(step))
        self.assertEqual(len(buf.wave_array), WAVE_DISPLAY_POINTS)

    def test_pulse_window_buffer_waits_for_30_filter_samples_at_low_fps(self) -> None:
        buf = PulseWindowBuffer(window_seconds=5.0)
        rgb = self._sample_rgb()
        for step in range(28):
            buf.append(step * 0.20, rgb, 0.1)
        self.assertFalse(buf.is_ready)

    def test_pulse_window_buffer_resets_across_long_face_loss_gap(self) -> None:
        buf = PulseWindowBuffer(window_seconds=5.0)
        rgb = self._sample_rgb()
        for step in range(21):
            buf.append(step * 0.10, rgb, 0.1)
        for step in range(15):
            buf.append(12.0 + step * (1.0 / 30.0), rgb, 0.1)
        self.assertFalse(buf.is_ready)

    def test_ubfc_loader_extracts_exact_150_sample_boundary_and_skips_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ubfc_dir = Path(tmp_dir)
            t = np.arange(150, dtype=np.float64) / 30.0
            exact_wave = " ".join(f"{val:.5f}" for val in np.sin(2.0 * np.pi * 1.2 * t))
            (ubfc_dir / "subject1_ground_truth.txt").write_text(exact_wave)
            (ubfc_dir / "subject10_ground_truth.txt").write_text("<html>404 Not Found</html>")
            with patch("pacemaker.train.UBFC_SUBJECTS", ("subject1", "subject10")):
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = _fetch_or_load_ubfc_pulses(ubfc_dir)
        self.assertEqual(len(rows), 1)

    def test_download_if_missing_removes_partial_file_on_network_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "sample.txt"

            def _fail_mid_download(_url: str, part_file: Path) -> None:
                part_file.write_text("partial-bytes")
                raise OSError("network dropped")

            with patch("pacemaker.train.urllib.request.urlretrieve", side_effect=_fail_mid_download):
                ok = _download_if_missing("https://example.invalid/data.txt", target)
            leftover_files = list(Path(tmp_dir).iterdir())
        self.assertEqual((ok, leftover_files), (False, []))

    def test_extract_video_windows_handles_corrupt_fps_and_extracts_window(self) -> None:
        face_frame = _load_sample_face_frame()

        class _FakeCapture:
            def __init__(self) -> None:
                self._left = 54

            def isOpened(self) -> bool:
                return True

            def get(self, _prop: int) -> float:
                return float("nan")

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self._left <= 0:
                    return False, None
                self._left -= 1
                return True, face_frame

            def release(self) -> None:
                pass

        mock_rois = {r: (10, 10, 30, 30) for r in ROI_REGIONS}
        mock_means = {r: np.array([130.0, 145.0, 110.0], dtype=np.float32) for r in ROI_REGIONS}
        with (
            patch("pacemaker.train.cv2.VideoCapture", return_value=_FakeCapture()),
            patch("pacemaker.train.FaceTracker.detect_and_extract_rois", return_value=(mock_rois, mock_means)),
            patch("pacemaker.train.sanitize_fps", return_value=6.0),
        ):
            rows = extract_video_windows(Path("clip.mp4"), label=LABEL_REAL, max_windows=1)
        self.assertEqual((len(rows), rows[0]["label"]), (1, LABEL_REAL))

    def test_collect_local_videos_ignores_non_video_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            samples = root / "samples"
            samples.mkdir()
            (samples / "notes.txt").write_text("ignore")
            rows = collect_local_videos(samples, root / "train")
        self.assertEqual(rows, [])

    def test_load_csv_instances_reads_feature_rows(self) -> None:
        rows = _load_csv_instances(DATA_DIR / "training_dataset_200.csv")
        self.assertEqual(len(rows), 200)

    def test_train_model_handles_empty_or_single_class_instances_gracefully(self) -> None:
        single_class = [{**{col: 0.5 for col in FEATURE_COLS}, "label": LABEL_REAL, "source": "r"}] * 5
        with contextlib.redirect_stdout(io.StringIO()):
            empty_res = train_model([])
            single_res = train_model(single_class)
        self.assertEqual((empty_res, single_res), ({}, {}))

    def test_train_model_rejects_invalid_cv_folds(self) -> None:
        with self.assertRaises(ValueError):
            train_model([], TrainingConfig(cv_folds=1))

    def test_train_model_adapts_folds_and_saves_pipeline_in_isolated_temp_dir(self) -> None:
        rng = np.random.default_rng(0)
        instances = []
        for idx in range(6):
            real_row = {col: float(0.6 + 0.05 * rng.normal()) for col in FEATURE_COLS}
            real_row.update({"label": LABEL_REAL, "source": f"real_{idx}"})
            fake_row = {col: float(-0.2 + 0.05 * rng.normal()) for col in FEATURE_COLS}
            fake_row.update({"label": LABEL_FAKE, "source": f"fake_{idx}"})
            instances.extend([real_row, fake_row])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cfg = TrainingConfig(
                output_model=tmp_path / "model.joblib",
                dataset_snapshot_csv=tmp_path / "snapshot.csv",
                cv_folds=10,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = train_model(instances, cfg)
            saved_exists = cfg.output_model.is_file()
        self.assertTrue(saved_exists and metrics["accuracy"] > 0.90)


if __name__ == "__main__":
    main()
