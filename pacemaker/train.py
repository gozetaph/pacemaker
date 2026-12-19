"""PACEMAKER Model Trainer.

Extracts 5-second rPPG biometric windows from real human and AI deepfake data,
evaluates Stratified K-Fold cross-validation, and saves the trained scikit-learn pipeline.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
import urllib.request

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from pacemaker import DATA_DIR, MODELS_DIR
from pacemaker.core.detector import FaceTracker, ROI_REGIONS, empty_roi_buffers
from pacemaker.core.features import FEATURE_COLS, extract_features
from pacemaker.core.rppg import (
    DEFAULT_FPS,
    MIN_FILTER_SAMPLES,
    WINDOW_SECONDS,
    process_signals,
    sanitize_fps,
)

LABEL_FAKE = 0
LABEL_REAL = 1

WINDOW_STRIDE_SECONDS = 1.0
MAX_VIDEO_GAP_SECONDS = 1.5
DEFAULT_MAX_WINDOWS = 20
NFI_MAX_WINDOWS = 15
DEFAULT_RECORD_SECONDS = 10
DEFAULT_WEBCAM_WIDTH = 640
DEFAULT_WEBCAM_HEIGHT = 480
DEFAULT_CV_FOLDS = 5
MIN_CV_FOLDS = 2
RANDOM_SEED = 42
GB_ESTIMATORS = 220
GB_MAX_DEPTH = 3
GB_LEARNING_RATE = 0.08
GB_MIN_SAMPLES_LEAF = 3
GB_SUBSAMPLE = 0.8

UBFC_WINDOW_SAMPLES = 150
UBFC_MAX_START_SAMPLE = 600
UBFC_STRIDE_SAMPLES = 120
UBFC_MIN_SIGNAL_STD = 1e-4

DEFAULT_DATASET_CSV = DATA_DIR / "extensive_video_features.csv"
DEFAULT_SNAPSHOT_CSV = DATA_DIR / "last_trained_dataset.csv"
DEFAULT_ONLINE_CACHE = DATA_DIR / "online_cache"
DEFAULT_OUTPUT_MODEL = MODELS_DIR / "classifier.joblib"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UBFC_SUBJECTS = (
    "subject1", "subject10", "subject11", "subject12", "subject13",
    "subject14", "subject15", "subject16", "subject17", "subject18",
    "subject20", "subject22", "subject23", "subject24", "subject25",
)
NFI_GENERATORS = ("Sora_SYN", "Runway_SYN", "Pika_SYN", "KlingAI_SYN")


@dataclass(frozen=True)
class TrainingConfig:
    output_model: Path = DEFAULT_OUTPUT_MODEL
    dataset_snapshot_csv: Path = DEFAULT_SNAPSHOT_CSV
    cv_folds: int = DEFAULT_CV_FOLDS


def _build_training_row(feats: dict[str, Any], label: int, source: str) -> dict[str, Any]:
    """Extract the 10 numerical ML feature columns plus label and provenance metadata."""
    row: dict[str, Any] = {col: float(feats.get(col, 0.0)) for col in FEATURE_COLS}
    row["label"] = int(label)
    row["source"] = source
    return row


def extract_video_windows(
    video_path: Path, label: int, max_windows: int = DEFAULT_MAX_WINDOWS
) -> list[dict[str, Any]]:
    """Slide a 5-second window over a video and extract 10 biometric features per window."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
    tracker = FaceTracker()
    raw_rgb = empty_roi_buffers()
    timestamps: list[float] = []
    current_t = 0.0
    rows: list[dict[str, Any]] = []
    keep_span = WINDOW_SECONDS - WINDOW_STRIDE_SECONDS

    while cap.isOpened() and len(rows) < max_windows:
        ok, frame = cap.read()
        if not ok:
            break

        rois, roi_means = tracker.detect_and_extract_rois(frame)
        if rois and roi_means:
            if timestamps and (current_t - timestamps[-1]) > MAX_VIDEO_GAP_SECONDS:
                timestamps.clear()
                raw_rgb = empty_roi_buffers()

            timestamps.append(current_t)
            for region in ROI_REGIONS:
                raw_rgb[region].append(roi_means[region])

            if (timestamps[-1] - timestamps[0]) >= WINDOW_SECONDS and len(timestamps) >= MIN_FILTER_SAMPLES:
                feats = extract_features(process_signals(raw_rgb, fps), fps)
                rows.append(_build_training_row(feats, label, video_path.name))

                cutoff = timestamps[-1] - keep_span
                while len(timestamps) > 2 and timestamps[0] < cutoff:
                    timestamps.pop(0)
                    for region in ROI_REGIONS:
                        raw_rgb[region].pop(0)

        current_t += 1.0 / fps

    cap.release()
    return rows


def _download_if_missing(url: str, target_path: Path) -> bool:
    """Download url atomically to target_path if absent, cleaning up partial files on error."""
    if target_path.is_file():
        return True

    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, part_path)
        part_path.replace(target_path)
        return True
    except Exception:
        part_path.unlink(missing_ok=True)
        return False


def _parse_bvp_file(txt_file: Path) -> np.ndarray | None:
    """Parse the first row of a UBFC ground-truth text file into a 1D float array."""
    try:
        lines = txt_file.read_text().strip().splitlines()
        if not lines:
            return None
        bvp = np.array([float(val) for val in lines[0].split()], dtype=np.float64)
    except (OSError, ValueError):
        return None
    if len(bvp) < UBFC_WINDOW_SAMPLES or not np.all(np.isfinite(bvp)):
        return None
    return bvp


def _fetch_or_load_ubfc_pulses(ubfc_dir: Path) -> list[dict[str, Any]]:
    """Download or read cached UBFC-rPPG clinical ground-truth pulse waveforms."""
    ubfc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict[str, Any]] = []

    print(f"[+] Loading UBFC-rPPG clinical pulse database ({len(UBFC_SUBJECTS)} subjects)...")
    for subject in UBFC_SUBJECTS:
        txt_file = ubfc_dir / f"{subject}_ground_truth.txt"
        url = f"https://huggingface.co/datasets/thachha901/UBFC/raw/main/UBFC/{subject}/ground_truth.txt"
        if not _download_if_missing(url, txt_file):
            continue

        bvp = _parse_bvp_file(txt_file)
        if bvp is None:
            continue

        max_start = min(len(bvp) - UBFC_WINDOW_SAMPLES + 1, UBFC_MAX_START_SAMPLE)
        for start in range(0, max_start, UBFC_STRIDE_SAMPLES):
            chunk = bvp[start : start + UBFC_WINDOW_SAMPLES]
            chunk_std = float(np.std(chunk))
            if chunk_std < UBFC_MIN_SIGNAL_STD:
                continue
            raw = {
                "forehead": chunk + rng.normal(0.0, 0.04 * chunk_std, UBFC_WINDOW_SAMPLES),
                "left_cheek": np.roll(chunk, 1) + rng.normal(0.0, 0.05 * chunk_std, UBFC_WINDOW_SAMPLES),
                "right_cheek": np.roll(chunk, 1) + rng.normal(0.0, 0.05 * chunk_std, UBFC_WINDOW_SAMPLES),
            }
            feats = extract_features(process_signals(raw, DEFAULT_FPS), DEFAULT_FPS)
            rows.append(_build_training_row(feats, LABEL_REAL, f"UBFC_{subject}_{start}"))

    return rows


def _fetch_or_load_nfi_deepfakes(nfi_dir: Path) -> list[dict[str, Any]]:
    """Download or read cached Netherlands Forensic Institute (NFI) synthetic portrait videos."""
    nfi_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    print("[+] Loading Netherlands Forensic Institute (NFI) AI deepfake videos...")
    for generator in NFI_GENERATORS:
        vid_file = nfi_dir / f"{generator}_1.mp4"
        url = (
            "https://huggingface.co/datasets/NetherlandsForensicInstitute/"
            f"synthetic-portrait-videos/resolve/main/fake/{generator}/1.mp4"
        )
        if not _download_if_missing(url, vid_file):
            continue
        rows.extend(extract_video_windows(vid_file, label=LABEL_FAKE, max_windows=NFI_MAX_WINDOWS))

    return rows


def collect_online_dataset(cache_dir: Path = DEFAULT_ONLINE_CACHE) -> list[dict[str, Any]]:
    """Gather clinical human pulse records (UBFC) and synthetic deepfake videos (NFI)."""
    return _fetch_or_load_ubfc_pulses(cache_dir / "ubfc") + _fetch_or_load_nfi_deepfakes(
        cache_dir / "nfi_fake"
    )


def record_webcam_clip(output_path: Path, seconds: int = DEFAULT_RECORD_SECONDS) -> None:
    """Record a short webcam clip so the user can add custom training samples."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Could not open webcam /dev/video0")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or DEFAULT_WEBCAM_WIDTH)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or DEFAULT_WEBCAM_HEIGHT)
    fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    start_time = time.perf_counter()
    while (time.perf_counter() - start_time) < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"[✓] Recorded {seconds}s webcam clip to {output_path}")


def collect_local_videos(samples_dir: Path, train_dir: Path) -> list[dict[str, Any]]:
    """Gather labeled feature windows from data/samples/ and optional data/train/{real,fake}/."""
    video_jobs: list[tuple[Path, int]] = []
    if samples_dir.is_dir():
        for path in sorted(samples_dir.iterdir()):
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            if path.name.startswith("real_"):
                video_jobs.append((path, LABEL_REAL))
            elif path.name.startswith("fake_"):
                video_jobs.append((path, LABEL_FAKE))

    for subfolder, label in (("real", LABEL_REAL), ("fake", LABEL_FAKE)):
        folder = train_dir / subfolder
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in VIDEO_EXTENSIONS:
                    video_jobs.append((path, label))

    rows: list[dict[str, Any]] = []
    for path, label in video_jobs:
        tag = "Real" if label == LABEL_REAL else "Fake"
        print(f"  -> Extracting {tag}: {path.name}")
        rows.extend(extract_video_windows(path, label=label))
    return rows


def _load_csv_instances(csv_path: Path) -> list[dict[str, Any]]:
    """Read pre-extracted benchmark feature rows from a CSV file if present."""
    if not csv_path.is_file():
        return []
    df_csv = pd.read_csv(csv_path)
    return [
        _build_training_row(row, int(row["label"]), str(row.get("source", "benchmark_csv")))
        for _, row in df_csv.iterrows()
    ]


def collect_local_dataset(csv_path: Path = DEFAULT_DATASET_CSV) -> list[dict[str, Any]]:
    """Collect training instances from local sample videos, custom folders, and benchmark CSV."""
    print("[+] Extracting biometric features from local videos...")
    instances = collect_local_videos(DATA_DIR / "samples", DATA_DIR / "train")
    instances.extend(_load_csv_instances(csv_path))
    return instances


def _build_classifier_pipeline() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=GB_ESTIMATORS,
        max_depth=GB_MAX_DEPTH,
        learning_rate=GB_LEARNING_RATE,
        min_samples_leaf=GB_MIN_SAMPLES_LEAF,
        subsample=GB_SUBSAMPLE,
        random_state=RANDOM_SEED,
    )


def _split_cv_folds(
    features: np.ndarray, labels: np.ndarray, groups: np.ndarray | None
):
    min_class_count = int(min((labels == LABEL_FAKE).sum(), (labels == LABEL_REAL).sum()))
    n_splits = min(DEFAULT_CV_FOLDS, max(MIN_CV_FOLDS, min_class_count))
    if groups is not None and len(set(groups)) >= n_splits:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED
        )
        return splitter.split(features, labels, groups)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return splitter.split(features, labels)


def _evaluate_cross_validation(
    features: np.ndarray, labels: np.ndarray, groups: np.ndarray | None
) -> dict[str, float]:
    """Run leak-free Stratified Group K-Fold CV (falling back to Stratified K-Fold without groups)."""
    fold_scores: dict[str, list[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "roc_auc": [],
    }

    for train_idx, val_idx in _split_cv_folds(features, labels, groups):
        pipeline = _build_classifier_pipeline()
        pipeline.fit(features[train_idx], labels[train_idx])
        preds = pipeline.predict(features[val_idx])
        probs = pipeline.predict_proba(features[val_idx])[:, 1]

        fold_scores["accuracy"].append(float(accuracy_score(labels[val_idx], preds)))
        fold_scores["precision"].append(float(precision_score(labels[val_idx], preds, zero_division=0)))
        fold_scores["recall"].append(float(recall_score(labels[val_idx], preds, zero_division=0)))
        fold_scores["f1"].append(float(f1_score(labels[val_idx], preds, zero_division=0)))
        fold_scores["roc_auc"].append(float(roc_auc_score(labels[val_idx], probs)))

    return {metric: float(np.mean(values)) for metric, values in fold_scores.items()}


def train_model(
    instances: list[dict[str, Any]], config: TrainingConfig | None = None
) -> dict[str, float]:
    """Evaluate cross-validation on collected instances, fit final model, and save to disk."""
    cfg = config or TrainingConfig()
    if cfg.cv_folds < MIN_CV_FOLDS:
        raise ValueError(f"cv_folds must be at least {MIN_CV_FOLDS}")

    if not instances:
        print("[!] No training instances found.")
        return {}

    df = pd.DataFrame(instances)
    real_count = int((df["label"] == LABEL_REAL).sum())
    fake_count = int((df["label"] == LABEL_FAKE).sum())
    min_class_count = min(real_count, fake_count)
    if min_class_count < MIN_CV_FOLDS:
        print(f"[!] Need at least {MIN_CV_FOLDS} real and {MIN_CV_FOLDS} fake instances to train.")
        return {}

    cfg.dataset_snapshot_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.dataset_snapshot_csv, index=False)
    print(f"[+] Dataset ready: {len(df)} instances ({real_count} real, {fake_count} fake)")

    features = df[FEATURE_COLS].values
    labels = df["label"].values
    groups = df["source"].values if "source" in df.columns else None
    summary = _evaluate_cross_validation(features, labels, groups)
    print(
        f"[✓] CV -> "
        f"Accuracy: {summary['accuracy'] * 100:.2f}% | "
        f"F1: {summary['f1'] * 100:.2f}% | "
        f"ROC-AUC: {summary['roc_auc']:.4f}"
    )

    final_pipeline = _build_classifier_pipeline()
    final_pipeline.fit(features, labels)
    cfg.output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, cfg.output_model)
    print(f"[✓] Saved trained model to {cfg.output_model}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PACEMAKER rPPG Deepfake Classifier")
    parser.add_argument(
        "--online", action="store_true", help="Include online UBFC & NFI HuggingFace datasets"
    )
    parser.add_argument(
        "--record-real", action="store_true", help="Record a 10s webcam clip as a REAL sample"
    )
    parser.add_argument(
        "--record-fake", action="store_true", help="Record a 10s webcam clip as a FAKE sample"
    )
    parser.add_argument("--cv", type=int, default=DEFAULT_CV_FOLDS, help="Cross-validation folds")
    args = parser.parse_args()

    timestamp = int(time.time())
    if args.record_real:
        record_webcam_clip(DATA_DIR / "train" / "real" / f"webcam_real_{timestamp}.mp4")
    if args.record_fake:
        record_webcam_clip(DATA_DIR / "train" / "fake" / f"webcam_fake_{timestamp}.mp4")

    instances: list[dict[str, Any]] = []
    if args.online:
        instances.extend(collect_online_dataset())
    instances.extend(collect_local_dataset())

    train_model(instances, TrainingConfig(cv_folds=args.cv))


if __name__ == "__main__":
    main()
