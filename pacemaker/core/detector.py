import os
import cv2
import numpy as np


def _find_model(filename):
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


MODEL_PATH = _find_model("face_detection_yunet_2023mar.onnx")


class FaceTracker:
    def __init__(self, score_threshold=0.6):
        self._detector = None
        if os.path.isfile(MODEL_PATH):
            try:
                self._detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (640, 480), score_threshold)
            except Exception as e:
                print(f"[FaceTracker] YuNet load error: {e}, falling back to Haar cascade")

        self._cascade = None
        if self._detector is None:
            self._cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        self._smooth_rois = None
        self._alpha = 0.30

    def detect_and_extract_rois(self, frame):
        h, w = frame.shape[:2]

        if self._detector is not None:
            # Optimize high-res phone/4K videos: downscale detection input to max 1080p
            max_dim = 1080
            if max(h, w) > max_dim:
                scale = float(max_dim) / max(h, w)
                dw, dh = int(w * scale), int(h * scale)
                small_frame = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
                self._detector.setInputSize((dw, dh))
                _, faces = self._detector.detect(small_frame)
                inv_scale = 1.0 / scale
            else:
                self._detector.setInputSize((w, h))
                _, faces = self._detector.detect(frame)
                inv_scale = 1.0

            if faces is not None and len(faces) > 0:
                # Always select primary face with highest confidence score
                faces = sorted(faces, key=lambda f: float(f[-1]), reverse=True)
                face = faces[0]
                lms = face[4:14].reshape((5, 2)) * inv_scale
                re, le, nose, rm, lm = lms[0], lms[1], lms[2], lms[3], lms[4]
                eye_vec = le - re
                eye_dist = max(15.0, float(np.linalg.norm(eye_vec)))
                u_eye = eye_vec / eye_dist
                u_up = np.array([u_eye[1], -u_eye[0]], dtype=np.float32)
                mid_eyes = (re + le) / 2.0

                # Forehead ROI: centered over mid-frontal bone (elevated 0.48 * eye_dist above eyes)
                # Bottom edge sits 0.35 * eye_dist above eyes, completely clearing eyebrows
                # Top edge sits 0.61 * eye_dist above eyes, completely clearing hairline
                fh_center = mid_eyes + u_up * (0.48 * eye_dist)
                fh_w = max(28, int(eye_dist * 0.58))
                fh_h = max(18, int(eye_dist * 0.26))
                fh_cx, fh_cy = int(fh_center[0]), int(fh_center[1])

                # Malar Cheeks: capillary beds on zygomatic arch, avoiding nose and lips
                down_offset = -u_up * (0.35 * eye_dist)
                rc_center = re + down_offset - u_eye * (0.10 * eye_dist)
                lc_center = le + down_offset + u_eye * (0.10 * eye_dist)

                rc_w = max(22, int(eye_dist * 0.38))
                rc_h = max(22, int(eye_dist * 0.38))
                rc_cx, rc_cy = int(rc_center[0]), int(rc_center[1])

                lc_w = max(22, int(eye_dist * 0.38))
                lc_h = max(22, int(eye_dist * 0.38))
                lc_cx, lc_cy = int(lc_center[0]), int(lc_center[1])

                raw_rois = {
                    "forehead": (max(0, fh_cx - fh_w // 2), max(0, fh_cy - fh_h // 2), min(w, fh_cx + fh_w // 2), min(h, fh_cy + fh_h // 2)),
                    "right_cheek": (max(0, rc_cx - rc_w // 2), max(0, rc_cy - rc_h // 2), min(w, rc_cx + rc_w // 2), min(h, rc_cy + rc_h // 2)),
                    "left_cheek": (max(0, lc_cx - lc_w // 2), max(0, lc_cy - lc_h // 2), min(w, lc_cx + lc_w // 2), min(h, lc_cy + lc_h // 2)),
                }
                return self._finalize_rois(raw_rois, frame)

        if self._cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
            if len(faces) > 0:
                fx, fy, fw, fh = faces[0]
                raw_rois = {
                    "forehead": (int(fx + 0.25 * fw), int(fy + 0.12 * fh), int(fx + 0.75 * fw), int(fy + 0.30 * fh)),
                    "left_cheek": (int(fx + 0.15 * fw), int(fy + 0.50 * fh), int(fx + 0.40 * fw), int(fy + 0.72 * fh)),
                    "right_cheek": (int(fx + 0.60 * fw), int(fy + 0.50 * fh), int(fx + 0.85 * fw), int(fy + 0.72 * fh)),
                }
                return self._finalize_rois(raw_rois, frame)

        return None, None

    def _finalize_rois(self, raw_rois, frame):
        if self._smooth_rois is None:
            self._smooth_rois = {k: np.array(v, dtype=np.float32) for k, v in raw_rois.items()}
        else:
            for k in raw_rois:
                self._smooth_rois[k] = self._alpha * np.array(raw_rois[k], dtype=np.float32) + (1.0 - self._alpha) * self._smooth_rois[k]

        final_rois = {k: self._smooth_rois[k].astype(int) for k in self._smooth_rois}
        roi_means = {}

        for k, (x1, y1, x2, y2) in final_rois.items():
            if x2 > x1 and y2 > y1:
                patch = frame[y1:y2, x1:x2]
                if patch.size > 0:
                    # Extract full mean [R, G, B] triplet from BGR frame
                    bgr_mean = patch.mean(axis=(0, 1))
                    roi_means[k] = np.array([bgr_mean[2], bgr_mean[1], bgr_mean[0]], dtype=np.float32)
                else:
                    roi_means[k] = np.zeros(3, dtype=np.float32)
            else:
                roi_means[k] = np.zeros(3, dtype=np.float32)

        return final_rois, roi_means
