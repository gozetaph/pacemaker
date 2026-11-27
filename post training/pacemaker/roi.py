import cv2
import numpy as np

FOREHEAD = [0, 1, 2, 3]
CHEEK_L  = [4, 5, 6, 7]
CHEEK_R  = [8, 9, 10, 11]


def _mask_mean(frame, landmarks, indices):
    h, w = frame.shape[:2]
    pts  = np.array([landmarks[i] for i in indices], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    pixels = frame[mask == 255]
    return pixels.mean(axis=0) if len(pixels) else None


def extract(frame, landmarks):
    bgr   = frame.astype(np.float32)
    means = [_mask_mean(bgr, landmarks, r) for r in [FOREHEAD, CHEEK_L, CHEEK_R]]
    valid = [m for m in means if m is not None]
    if not valid:
        return None
    return np.mean(valid, axis=0)[[2, 1, 0]]
