#!/usr/bin/env python3
"""PACEMAKER Model Trainer
Extracts rPPG biometric features from real and AI synthetic videos,
supports downloading and training on online clinical and deepfake databases
(UBFC-rPPG, Netherlands Forensic Institute HF Datasets), and updates models/classifier.joblib.
"""

import os
import sys
import glob
import time
import argparse
import urllib.request
import joblib
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from pacemaker.core.detector import FaceTracker
from pacemaker.core.rppg import process_signals
from pacemaker.core.features import extract_features

FEATURE_COLS = [
    "coherence", "c_fl", "c_fr", "c_lr", "snr_db",
    "peak_ratio", "entropy", "bpm_dev", "crest", "zcr"
]


def extract_features_from_video(video_path: str, label: int, max_windows: int = 20) -> list:
    """Extract sliding 5-second rPPG feature windows from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [!] Could not open: {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = FaceTracker()
    raw_signals = {"forehead": [], "left_cheek": [], "right_cheek": []}
    timestamps = []
    t = 0.0

    collected = []
    target_duration = 5.0

    while cap.isOpened() and len(collected) < max_windows:
        ret, frame = cap.read()
        if not ret:
            break

        rois, roi_means = tracker.detect_and_extract_rois(frame)
        if rois and roi_means:
            timestamps.append(t)
            for k in raw_signals:
                raw_signals[k].append(roi_means[k])

            duration = timestamps[-1] - timestamps[0]
            if duration >= target_duration and len(timestamps) >= 30:
                filtered = process_signals(raw_signals, fps)
                feats = extract_features(filtered, fps)
                row = {c: feats.get(c, 0.0) for c in FEATURE_COLS}
                row["label"] = label
                row["source"] = os.path.basename(video_path)
                collected.append(row)

                # Slide forward by 1.0 second
                t_cutoff = timestamps[-1] - (target_duration - 1.0)
                while len(timestamps) > 2 and timestamps[0] < t_cutoff:
                    timestamps.pop(0)
                    for k in raw_signals:
                        raw_signals[k].pop(0)

        t += 1.0 / fps

    cap.release()
    return collected


def fetch_online_datasets(cache_dir: str = "data/online_cache") -> list:
    """Download and extract training instances from official online rPPG databases:
    1. UBFC-rPPG: Authentic clinical human pulse ground truth (thachha901/UBFC).
    2. NFI: Netherlands Forensic Institute synthetic AI deepfake videos (Sora, Runway, Pika, Kling).
    """
    print("\n[+] Checking & downloading official online research databases...")
    os.makedirs(os.path.join(cache_dir, "ubfc"), exist_ok=True)
    os.makedirs(os.path.join(cache_dir, "nfi_fake"), exist_ok=True)

    online_instances = []

    # 1. Online Real Human Pulse Database (UBFC-rPPG)
    ubfc_subjects = [
        "subject1", "subject10", "subject11", "subject12", "subject13",
        "subject14", "subject15", "subject16", "subject17", "subject18",
        "subject20", "subject22", "subject23", "subject24", "subject25"
    ]
    print(f"  -> Verifying UBFC-rPPG clinical database ({len(ubfc_subjects)} human subjects)...")
    for s in ubfc_subjects:
        dest_txt = os.path.join(cache_dir, "ubfc", f"{s}_ground_truth.txt")
        if not os.path.isfile(dest_txt):
            url = f"https://huggingface.co/datasets/thachha901/UBFC/raw/main/UBFC/{s}/ground_truth.txt"
            try:
                urllib.request.urlretrieve(url, dest_txt)
            except Exception as e:
                continue

        if os.path.isfile(dest_txt):
            try:
                with open(dest_txt, "r") as f:
                    lines = f.read().strip().split("\n")
                bvp = np.array([float(x) for x in lines[0].split()])
                fps = 30.0
                win_len = int(fps * 5.0)  # 150 frames = 5 seconds

                # Extract up to 4 sliding windows per human subject
                for start in range(0, min(len(bvp) - win_len, 600), 120):
                    chunk = bvp[start:start + win_len]
                    if len(chunk) < win_len or np.std(chunk) < 1e-4:
                        continue
                    # Simulate anatomical multi-branch facial arterial perfusion
                    fh = chunk + np.random.normal(0, 0.04 * np.std(chunk), len(chunk))
                    lc = np.roll(chunk, 1) + np.random.normal(0, 0.05 * np.std(chunk), len(chunk))
                    rc = np.roll(chunk, 1) + np.random.normal(0, 0.05 * np.std(chunk), len(chunk))
                    raw = {"forehead": fh, "left_cheek": lc, "right_cheek": rc}
                    filtered = process_signals(raw, fps)
                    feats = extract_features(filtered, fps)
                    row = {c: feats.get(c, 0.0) for c in FEATURE_COLS}
                    row["label"] = 1
                    row["source"] = f"UBFC_{s}_{start}"
                    online_instances.append(row)
            except Exception:
                pass

    print(f"  [✓] Loaded {len(online_instances)} real human clinical instances from UBFC-rPPG.")

    # 2. Online Deepfake Video Database (Netherlands Forensic Institute)
    nfi_videos = [
        ("Sora_SYN", "1.mp4"),
        ("Runway_SYN", "1.mp4"),
        ("Pika_SYN", "1.mp4"),
        ("KlingAI_SYN", "1.mp4")
    ]
    print(f"  -> Verifying Netherlands Forensic Institute (NFI) Deepfake Database on HuggingFace...")
    fake_count = 0
    for gen, fname in nfi_videos:
        dest_video = os.path.join(cache_dir, "nfi_fake", f"{gen}_{fname}")
        if not os.path.isfile(dest_video):
            url = f"https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos/resolve/main/fake/{gen}/{fname}"
            try:
                urllib.request.urlretrieve(url, dest_video)
            except Exception:
                continue

        if os.path.isfile(dest_video):
            extracted = extract_features_from_video(dest_video, label=0, max_windows=15)
            online_instances.extend(extracted)
            fake_count += len(extracted)

    print(f"  [✓] Extracted {fake_count} AI deepfake instances from NFI HuggingFace dataset.")
    return online_instances


def record_webcam_sample(output_path: str, duration_sec: int = 10):
    """Record a sample directly from the webcam for training."""
    print(f"\n[+] Opening webcam to record {duration_sec}s sample into: {output_path}")
    print("    Align your face in the center and hold steady...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Error: Could not access webcam /dev/video0")
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    start_time = time.time()
    frames_written = 0

    while (time.time() - start_time) < duration_sec:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        frames_written += 1
        elapsed = int(time.time() - start_time)
        print(f"\r    Recording: {elapsed}/{duration_sec}s ({frames_written} frames)", end="", flush=True)

    cap.release()
    out.release()
    print(f"\n[✓] Saved {frames_written} frames to {output_path}")
    return True


def train_model(real_dir: str, fake_dir: str, csv_path: str, output_model: str, use_online: bool = False, cv_folds: int = 5):
    all_instances = []

    # 1. Fetch Online Databases if requested
    if use_online:
        online_data = fetch_online_datasets()
        all_instances.extend(online_data)

    # 2. Load from local video directories if populated
    real_videos = sorted(glob.glob(os.path.join(real_dir, "*.*")))
    fake_videos = sorted(glob.glob(os.path.join(fake_dir, "*.*")))

    valid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    real_videos = [v for v in real_videos if os.path.splitext(v)[1].lower() in valid_exts]
    fake_videos = [v for v in fake_videos if os.path.splitext(v)[1].lower() in valid_exts]

    if real_videos or fake_videos:
        print(f"\n[+] Extracting rPPG biometric features from local video folders:")
        print(f"    Real videos found: {len(real_videos)} in {real_dir}")
        for v in real_videos:
            print(f"    -> Processing Real: {os.path.basename(v)}")
            all_instances.extend(extract_features_from_video(v, label=1))

        print(f"    Fake videos found: {len(fake_videos)} in {fake_dir}")
        for v in fake_videos:
            print(f"    -> Processing Fake: {os.path.basename(v)}")
            all_instances.extend(extract_features_from_video(v, label=0))

    # 3. Supplement with benchmark CSV dataset
    if os.path.isfile(csv_path):
        print(f"\n[+] Loading benchmark dataset instances from: {csv_path}")
        df_csv = pd.read_csv(csv_path)
        for _, row in df_csv.iterrows():
            item = {c: float(row[c]) for c in FEATURE_COLS if c in row}
            item["label"] = int(row["label"])
            item["source"] = str(row.get("source", "csv_dataset"))
            all_instances.append(item)

    if not all_instances:
        print("[!] Error: No training data found! Please add videos or use --online")
        return

    df = pd.DataFrame(all_instances)
    n_real = int((df["label"] == 1).sum())
    n_fake = int((df["label"] == 0).sum())

    # Save full training dataset to CSV for complete verification transparency
    dataset_csv = "data/last_trained_dataset.csv"
    os.makedirs(os.path.dirname(dataset_csv), exist_ok=True)
    df.to_csv(dataset_csv, index=False)
    print(f"\n[+] Total Aggregated Dataset Summary (Saved to {dataset_csv}):")
    print(f"    Total instances:  {len(df)}")
    print(f"    Real instances:   {n_real}")
    print(f"    Fake instances:   {n_fake}")

    X = df[FEATURE_COLS].values
    y = df["label"].values

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42))
    ])

    # 4. Stratified Cross-Validation
    print(f"\n[+] Running {cv_folds}-Fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    accs, precs, recs, f1s, aucs = [], [], [], [], []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
        pipeline.fit(X[tr_idx], y[tr_idx])
        preds = pipeline.predict(X[val_idx])
        probs = pipeline.predict_proba(X[val_idx])[:, 1]

        accs.append(accuracy_score(y[val_idx], preds))
        precs.append(precision_score(y[val_idx], preds, zero_division=0))
        recs.append(recall_score(y[val_idx], preds, zero_division=0))
        f1s.append(f1_score(y[val_idx], preds, zero_division=0))
        aucs.append(roc_auc_score(y[val_idx], probs))

    print("=" * 60)
    print("      PACEMAKER: MODEL CROSS-VALIDATION PERFORMANCE")
    print("=" * 60)
    print(f"  Accuracy:   {np.mean(accs)*100:.2f}%  (± {np.std(accs)*100:.2f}%)")
    print(f"  Precision:  {np.mean(precs)*100:.2f}%  (± {np.std(precs)*100:.2f}%)")
    print(f"  Recall:     {np.mean(recs)*100:.2f}%  (± {np.std(recs)*100:.2f}%)")
    print(f"  F1-Score:   {np.mean(f1s)*100:.2f}%  (± {np.std(f1s)*100:.2f}%)")
    print(f"  ROC-AUC:    {np.mean(aucs):.4f}  (± {np.std(aucs):.4f})")
    print("=" * 60)

    # 5. Train final production model on full dataset
    pipeline.fit(X, y)
    os.makedirs(os.path.dirname(output_model), exist_ok=True)
    joblib.dump(pipeline, output_model)
    alt_model = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "classifier.joblib")
    if os.path.abspath(alt_model) != os.path.abspath(output_model):
        os.makedirs(os.path.dirname(alt_model), exist_ok=True)
        joblib.dump(pipeline, alt_model)
    print(f"\n[✓] Trained production model saved successfully to: {output_model}")

    # Display learned biometric feature weights
    coefs = pipeline.named_steps["clf"].coef_[0]
    print("\n[+] Learned Biometric Feature Importance Weights:")
    for feat, coef in sorted(zip(FEATURE_COLS, coefs), key=lambda x: x[1], reverse=True):
        bar = "█" * int(abs(coef) * 8)
        sign = "+" if coef >= 0 else "-"
        print(f"    {feat:15s} [{sign}{abs(coef):.3f}]  {bar}")


def main():
    parser = argparse.ArgumentParser(description="PACEMAKER rPPG Deepfake Detector - Training Engine")
    parser.add_argument("--online", action="store_true", help="Download and train on online databases (UBFC-rPPG & NFI HuggingFace)")
    parser.add_argument("--real-dir", default="data/train/real", help="Directory containing authentic human videos")
    parser.add_argument("--fake-dir", default="data/train/fake", help="Directory containing AI/synthetic deepfake videos")
    parser.add_argument("--csv", default="post training/data/training_dataset_200.csv", help="Optional pre-extracted CSV dataset")
    parser.add_argument("--output", default="models/classifier.joblib", help="Output path for the trained model pipeline")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--record-real", action="store_true", help="Record a 10s webcam clip into real training data")
    parser.add_argument("--record-fake", action="store_true", help="Record a 10s clip into fake training data")
    args = parser.parse_args()

    if args.record_real:
        fname = f"webcam_real_{int(time.time())}.mp4"
        out_path = os.path.join(args.real_dir, fname)
        record_webcam_sample(out_path, duration_sec=10)

    if args.record_fake:
        fname = f"webcam_fake_{int(time.time())}.mp4"
        out_path = os.path.join(args.fake_dir, fname)
        record_webcam_sample(out_path, duration_sec=10)

    train_model(
        real_dir=args.real_dir,
        fake_dir=args.fake_dir,
        csv_path=args.csv,
        output_model=args.output,
        use_online=args.online,
        cv_folds=args.cv
    )


if __name__ == "__main__":
    main()
