import os
import joblib
import numpy as np

FEATURE_COLS = [
    "coherence", "c_fl", "c_fr", "c_lr", "snr_db",
    "peak_ratio", "entropy", "bpm_dev", "crest", "zcr"
]


def _find_model(filename="classifier.joblib"):
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", filename),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", filename),
        os.path.join(os.getcwd(), "models", filename),
        os.path.join(os.getcwd(), "pacemaker", "models", filename),
    ]
    existing = [c for c in candidates if os.path.isfile(c)]
    if existing:
        return max(existing, key=os.path.getmtime)
    return candidates[0]


class DeepfakeClassifier:
    """Biometric Discrimination Engine combining trained Machine Learning pipeline
    (StandardScaler + LogisticRegression on rPPG feature vectors) with NFI Physiological Gates.
    """

    def __init__(self, coherence_threshold: float = 0.10, model_path: str = None):
        self.coherence_threshold = coherence_threshold
        self._model = None
        path = model_path or _find_model("classifier.joblib")
        if os.path.isfile(path):
            try:
                self._model = joblib.load(path)
            except Exception as e:
                print(f"[DeepfakeClassifier] Warning: Could not load trained ML model from {path}: {e}")

    def predict(self, feats: dict) -> dict:
        prominence = feats.get("prominence", 1.0)
        coherence = feats.get("coherence", 0.0)
        snr_db = feats.get("snr_db", -5.0)
        bpm = feats.get("bpm", 0.0)

        # 1. Heuristic component scores
        c_score = float(np.clip((coherence - 0.08) / 0.32, 0.0, 1.0))
        p_score = float(np.clip((prominence - 2.0) / 4.0, 0.0, 1.0))
        s_score = float(np.clip((snr_db + 2.0) / 5.0, 0.0, 1.0))
        bpm_valid = 1.0 if (48.0 <= bpm <= 140.0) else 0.0
        time_freq_agreement = feats.get("time_freq_agreement", 0.0)
        tf_score = float(time_freq_agreement)

        heuristic_prob = float(
            0.30 * c_score +
            0.30 * p_score +
            0.15 * s_score +
            0.15 * tf_score +
            0.10 * bpm_valid
        )

        # 2. Machine Learning Pipeline Inference (when trained model is loaded)
        if self._model is not None:
            try:
                x_vec = np.array([[float(feats.get(c, 0.0)) for c in FEATURE_COLS]], dtype=np.float64)
                ml_prob = float(self._model.predict_proba(x_vec)[0, 1])
                prob_real = float(0.70 * ml_prob + 0.30 * heuristic_prob)
            except Exception:
                prob_real = heuristic_prob
        else:
            prob_real = heuristic_prob

        c_fl = feats.get("c_fl", 0.0)
        c_fr = feats.get("c_fr", 0.0)
        max_facial_corr = max(c_fl, c_fr)
        min_facial_corr = min(c_fl, c_fr)

        # Multi-Biometric Authenticity Gate (with Asymmetrical Real-World Lighting Compensation):
        # A deepfake displays synthetic artifacts:
        # 1. Both cheeks are anti-phase to the midline frontal bone (pure synthetic frame-to-frame noise):
        both_antiphase = (c_fl < -0.05 and c_fr < -0.05)
        # 2. No facial region possesses positive cardiac synchrony:
        no_arterial_sync = (max_facial_corr < 0.08)
        # 3. Pathological SNR or low ML probability:
        low_signal_quality = (snr_db < -5.5) or (prob_real < 0.30)

        is_fake = both_antiphase or no_arterial_sync or low_signal_quality
        is_real = (not is_fake) and (max_facial_corr >= 0.10) and (prob_real >= 0.40) and (bpm_valid > 0)

        # High-Prominence Systolic Override: if peak is extraordinarily sharp (> 4.0x) with valid HR and in-phase primary branch
        if not is_real and (prominence >= 4.0) and (max_facial_corr >= 0.12) and (bpm_valid > 0) and (not both_antiphase):
            is_real = True

        verdict = "REAL" if is_real else "FAKE"
        if is_real:
            confidence = prob_real
        else:
            fake_conf = 1.0 - prob_real
            if both_antiphase or no_arterial_sync:
                fake_conf = max(fake_conf, 0.75 + min(0.20, abs(min_facial_corr)))
            confidence = fake_conf

        return {
            "verdict": verdict,
            "is_real": is_real,
            "confidence": round(confidence * 100.0, 1),
            "prob_real": round(prob_real, 4),
            "bpm": bpm,
            "peak_bpm": feats.get("peak_bpm", 0.0),
            "delta_bpm": feats.get("delta_bpm", 0.0),
            "time_freq_agreement": round(time_freq_agreement, 3),
            "snr_db": round(snr_db, 1),
            "coherence": round(coherence, 3),
            "prominence": round(prominence, 2),
            "c_fl": round(c_fl, 3),
            "c_fr": round(c_fr, 3)
        }
