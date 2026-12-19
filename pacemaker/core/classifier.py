from pathlib import Path
from typing import Any

import joblib
import numpy as np

from pacemaker import MODELS_DIR
from pacemaker.core.features import FEATURE_COLS

DEFAULT_MODEL = MODELS_DIR / "classifier.joblib"

MIN_VALID_BPM = 48.0
MAX_VALID_BPM = 140.0

ML_BLEND_WEIGHT = 0.70
HEURISTIC_BLEND_WEIGHT = 0.30

# Heuristic score weights (sum to 1.0)
COHERENCE_WEIGHT = 0.30
PROMINENCE_WEIGHT = 0.30
SNR_WEIGHT = 0.15
AGREEMENT_WEIGHT = 0.15
VALID_BPM_WEIGHT = 0.10

# Heuristic linear scaling windows (lower_bound, span)
DEFAULT_SNR_DB = -5.0
COHERENCE_SCORE_LOWER = 0.08
COHERENCE_SCORE_SPAN = 0.32
PROMINENCE_SCORE_LOWER = 2.0
PROMINENCE_SCORE_SPAN = 4.0
SNR_SCORE_LOWER = -2.0
SNR_SCORE_SPAN = 5.0

# Biological authenticity thresholds
ANTIPHASE_CORR_LIMIT = -0.05
MIN_ARTERIAL_SYNC = 0.08
REAL_ARTERIAL_SYNC = 0.10
MIN_SIGNAL_SNR_DB = -5.5
REAL_PROB_THRESHOLD = 0.40
FAKE_CONFIDENCE_FLOOR = 0.75
MAX_ANTIPHASE_CONFIDENCE_BOOST = 0.20


def _scale_to_unit(value: float, lower: float, span: float) -> float:
    """Linearly clamp value from [lower, lower + span] into [0.0, 1.0]."""
    return float(np.clip((value - lower) / span, 0.0, 1.0))


class DeepfakeClassifier:
    """Decides REAL vs FAKE by combining a trained ML model with biological blood-flow rules."""

    def __init__(self, model_path: Path = DEFAULT_MODEL) -> None:
        self._model = None
        path = Path(model_path)
        if path.is_file():
            try:
                self._model = joblib.load(path)
            except Exception as exc:
                print(f"[DeepfakeClassifier] Could not load model {path}: {exc}")

    def predict(self, feats: dict[str, Any]) -> dict[str, Any]:
        """Classify a 5-second biometric feature dictionary into REAL or FAKE with telemetry."""
        heuristic_prob = self._compute_heuristic_probability(feats)
        prob_real = self._blend_ml_probability(feats, heuristic_prob)
        is_real, confidence = self._evaluate_authenticity(feats, prob_real)

        return {
            "verdict": "REAL" if is_real else "FAKE",
            "is_real": is_real,
            "confidence": round(confidence * 100.0, 1),
            "prob_real": round(prob_real, 4),
            "bpm": float(feats.get("bpm", 0.0)),
            "snr_db": round(float(feats.get("snr_db", DEFAULT_SNR_DB)), 1),
            "coherence": round(float(feats.get("coherence", 0.0)), 3),
            "prominence": round(float(feats.get("prominence", 1.0)), 2),
            "c_fl": round(float(feats.get("c_fl", 0.0)), 3),
            "c_fr": round(float(feats.get("c_fr", 0.0)), 3),
        }

    @staticmethod
    def _compute_heuristic_probability(feats: dict[str, Any]) -> float:
        """Score physiological pulse quality in [0.0, 1.0] using domain rules."""
        coherence_score = _scale_to_unit(
            float(feats.get("coherence", 0.0)), COHERENCE_SCORE_LOWER, COHERENCE_SCORE_SPAN
        )
        prominence_score = _scale_to_unit(
            float(feats.get("prominence", 1.0)), PROMINENCE_SCORE_LOWER, PROMINENCE_SCORE_SPAN
        )
        snr_score = _scale_to_unit(
            float(feats.get("snr_db", DEFAULT_SNR_DB)), SNR_SCORE_LOWER, SNR_SCORE_SPAN
        )
        agreement_score = float(feats.get("time_freq_agreement", 0.0))
        bpm = float(feats.get("bpm", 0.0))
        valid_bpm_score = 1.0 if (MIN_VALID_BPM <= bpm <= MAX_VALID_BPM) else 0.0

        return (
            COHERENCE_WEIGHT * coherence_score
            + PROMINENCE_WEIGHT * prominence_score
            + SNR_WEIGHT * snr_score
            + AGREEMENT_WEIGHT * agreement_score
            + VALID_BPM_WEIGHT * valid_bpm_score
        )

    def _blend_ml_probability(self, feats: dict[str, Any], heuristic_prob: float) -> float:
        """Combine scikit-learn posterior probability (70%) with physiological rules (30%)."""
        if self._model is None:
            return heuristic_prob

        feature_row = np.array(
            [[float(feats.get(col, 0.0)) for col in FEATURE_COLS]], dtype=np.float64
        )
        if not np.all(np.isfinite(feature_row)):
            return heuristic_prob

        ml_prob = float(self._model.predict_proba(feature_row)[0, 1])
        return ML_BLEND_WEIGHT * ml_prob + HEURISTIC_BLEND_WEIGHT * heuristic_prob

    @staticmethod
    def _evaluate_authenticity(feats: dict[str, Any], prob_real: float) -> tuple[bool, float]:
        """Verify arterial forehead-to-cheek synchrony and compute verdict confidence."""
        c_fl = float(feats.get("c_fl", 0.0))
        c_fr = float(feats.get("c_fr", 0.0))
        snr_db = float(feats.get("snr_db", DEFAULT_SNR_DB))
        bpm = float(feats.get("bpm", 0.0))

        # Using max(c_fl, c_fr) protects real humans when asymmetric room light shadows one cheek
        best_cheek_sync = max(c_fl, c_fr)
        worst_cheek_sync = min(c_fl, c_fr)

        has_arterial_sync = best_cheek_sync >= REAL_ARTERIAL_SYNC
        has_clean_signal = snr_db >= MIN_SIGNAL_SNR_DB
        has_valid_bpm = MIN_VALID_BPM <= bpm <= MAX_VALID_BPM
        is_real = (
            has_arterial_sync
            and has_clean_signal
            and has_valid_bpm
            and (prob_real >= REAL_PROB_THRESHOLD)
        )

        if is_real:
            return True, prob_real

        confidence = 1.0 - prob_real
        both_antiphase = (c_fl < ANTIPHASE_CORR_LIMIT) and (c_fr < ANTIPHASE_CORR_LIMIT)
        lacks_arterial_sync = best_cheek_sync < MIN_ARTERIAL_SYNC
        if both_antiphase or lacks_arterial_sync:
            boost = min(MAX_ANTIPHASE_CONFIDENCE_BOOST, abs(worst_cheek_sync))
            confidence = max(confidence, FAKE_CONFIDENCE_FLOOR + boost)
        return False, confidence
