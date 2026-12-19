import cv2
import numpy as np

from pacemaker import MODELS_DIR

YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
ROI_REGIONS = ("forehead", "left_cheek", "right_cheek")

DEFAULT_SCORE_THRESHOLD = 0.6
DEFAULT_DETECTOR_INPUT_SIZE = (640, 480)
MAX_DETECTION_DIMENSION = 1080
MIN_COLOR_CHANNELS = 3
MIN_FRAME_SIDE_PX = 2
ROI_SMOOTHING_WEIGHT = 0.30
MIN_EYE_DISTANCE_PX = 15.0

# Anatomical landmark ratios relative to inter-ocular distance (keeps boxes off eyebrows & mouth shadows)
FOREHEAD_UP_RATIO = 0.48
FOREHEAD_WIDTH_RATIO = 0.58
FOREHEAD_HEIGHT_RATIO = 0.26
MIN_FOREHEAD_SIZE_PX = (28, 18)

CHEEK_DOWN_RATIO = 0.35
CHEEK_OUTWARD_RATIO = 0.10
CHEEK_SIZE_RATIO = 0.38
MIN_CHEEK_SIZE_PX = 22

type Box = tuple[int, int, int, int]


def empty_roi_buffers() -> dict[str, list[np.ndarray]]:
    """Create empty RGB history lists for each tracked facial region."""
    return {region: [] for region in ROI_REGIONS}


def _clamp_box(center: np.ndarray, box_size: tuple[int, int], frame_size: tuple[int, int]) -> Box:
    """Create a (x1, y1, x2, y2) bounding box clamped safely inside [0, frame_w] x [0, frame_h]."""
    box_w, box_h = box_size
    frame_w, frame_h = frame_size
    cx, cy = int(center[0]), int(center[1])
    x1 = min(frame_w, max(0, cx - box_w // 2))
    y1 = min(frame_h, max(0, cy - box_h // 2))
    x2 = min(frame_w, max(0, cx + box_w // 2))
    y2 = min(frame_h, max(0, cy + box_h // 2))
    return (x1, y1, x2, y2)


class FaceTracker:
    """Detects the primary face and tracks three pulse-rich skin regions (Forehead & Cheeks)."""

    def __init__(self, score_threshold: float = DEFAULT_SCORE_THRESHOLD) -> None:
        if not YUNET_MODEL.is_file():
            raise FileNotFoundError(f"Missing YuNet face model: {YUNET_MODEL}")

        self._detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL), "", DEFAULT_DETECTOR_INPUT_SIZE, score_threshold
        )
        self._smoothed_boxes: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        """Clear smoothed ROI history after face loss or video loop discontinuities."""
        self._smoothed_boxes = None

    def detect_and_extract_rois(
        self, frame: np.ndarray
    ) -> tuple[dict[str, Box] | None, dict[str, np.ndarray] | None]:
        """Locate forehead and cheek boxes on a BGR frame and return smoothed boxes + mean RGB."""
        if (
            frame is None
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] < MIN_COLOR_CHANNELS
            or min(frame.shape[:2]) < MIN_FRAME_SIDE_PX
        ):
            self.reset()
            return None, None

        bgr_frame = frame[:, :, :MIN_COLOR_CHANNELS]
        eyes = self._detect_eye_landmarks(bgr_frame)
        if eyes is None:
            self.reset()
            return None, None

        frame_h, frame_w = bgr_frame.shape[:2]
        raw_rois = self._compute_anatomical_rois(eyes[0], eyes[1], (frame_w, frame_h))
        smoothed_rois = self._smooth_rois(raw_rois)
        roi_means = self._sample_mean_rgb(bgr_frame, smoothed_rois)
        return smoothed_rois, roi_means

    def _detect_eye_landmarks(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Run YuNet on a <=1080p view of the frame and return (right_eye, left_eye) coordinates."""
        frame_h, frame_w = frame.shape[:2]
        largest_side = max(frame_h, frame_w)
        if largest_side > MAX_DETECTION_DIMENSION:
            scale = MAX_DETECTION_DIMENSION / float(largest_side)
            detect_size = (max(1, int(frame_w * scale)), max(1, int(frame_h * scale)))
            detect_input = cv2.resize(frame, detect_size, interpolation=cv2.INTER_AREA)
            inv_scale = 1.0 / scale
        else:
            detect_size = (frame_w, frame_h)
            detect_input = frame
            inv_scale = 1.0

        self._detector.setInputSize(detect_size)
        _, faces = self._detector.detect(detect_input)
        if faces is None or len(faces) == 0:
            return None

        best_face = max(faces, key=lambda face: float(face[-1]))
        landmarks = best_face[4:14].reshape((5, 2)) * inv_scale
        return landmarks[0], landmarks[1]

    @staticmethod
    def _compute_anatomical_rois(
        right_eye: np.ndarray, left_eye: np.ndarray, frame_size: tuple[int, int]
    ) -> dict[str, Box]:
        """Anchor roll-compensated forehead and cheek boxes to the inter-ocular axis."""
        eye_vec = left_eye - right_eye
        eye_dist = max(MIN_EYE_DISTANCE_PX, float(np.linalg.norm(eye_vec)))
        eye_axis = eye_vec / eye_dist
        up_axis = np.array([eye_axis[1], -eye_axis[0]], dtype=np.float32)
        mid_eyes = (right_eye + left_eye) / 2.0

        forehead_center = mid_eyes + up_axis * (FOREHEAD_UP_RATIO * eye_dist)
        forehead_size = (
            max(MIN_FOREHEAD_SIZE_PX[0], int(eye_dist * FOREHEAD_WIDTH_RATIO)),
            max(MIN_FOREHEAD_SIZE_PX[1], int(eye_dist * FOREHEAD_HEIGHT_RATIO)),
        )

        down_shift = -up_axis * (CHEEK_DOWN_RATIO * eye_dist)
        outward_shift = eye_axis * (CHEEK_OUTWARD_RATIO * eye_dist)
        cheek_side = max(MIN_CHEEK_SIZE_PX, int(eye_dist * CHEEK_SIZE_RATIO))
        cheek_size = (cheek_side, cheek_side)

        return {
            "forehead": _clamp_box(forehead_center, forehead_size, frame_size),
            "right_cheek": _clamp_box(right_eye + down_shift - outward_shift, cheek_size, frame_size),
            "left_cheek": _clamp_box(left_eye + down_shift + outward_shift, cheek_size, frame_size),
        }

    def _smooth_rois(self, raw_rois: dict[str, Box]) -> dict[str, Box]:
        """Apply exponential moving average smoothing so subtle pixel jitter does not corrupt rPPG."""
        if self._smoothed_boxes is None:
            self._smoothed_boxes = {
                region: np.array(box, dtype=np.float32) for region, box in raw_rois.items()
            }
        else:
            keep_weight = 1.0 - ROI_SMOOTHING_WEIGHT
            for region, box in raw_rois.items():
                self._smoothed_boxes[region] = (
                    ROI_SMOOTHING_WEIGHT * np.array(box, dtype=np.float32)
                    + keep_weight * self._smoothed_boxes[region]
                )

        return {
            region: (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            for region, box in self._smoothed_boxes.items()
        }

    @staticmethod
    def _sample_mean_rgb(frame: np.ndarray, rois: dict[str, Box]) -> dict[str, np.ndarray]:
        """Compute average [R, G, B] color inside each BGR frame patch."""
        roi_means: dict[str, np.ndarray] = {}
        for region, (x1, y1, x2, y2) in rois.items():
            patch = frame[y1:y2, x1:x2]
            if patch.size > 0:
                mean_bgr = patch.mean(axis=(0, 1))
                roi_means[region] = np.array(
                    [mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float32
                )
            else:
                roi_means[region] = np.zeros(3, dtype=np.float32)
        return roi_means
