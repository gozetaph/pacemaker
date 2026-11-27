import numpy as np
from scipy.signal import detrend, butter, filtfilt


def _bandpass(signal, fps, low=0.75, high=2.5):
    nyq  = fps / 2.0
    b, a = butter(4, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal)


def _normalize(x):
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def chrom(rgb):
    n       = _normalize(rgb)
    R, G, B = n[:, 0], n[:, 1], n[:, 2]
    Xs      = 3 * R - 2 * G
    Ys      = 1.5 * R + G - 1.5 * B
    alpha   = Xs.std() / (Ys.std() + 1e-8)
    return Xs - alpha * Ys


def pos(rgb):
    n     = _normalize(rgb)
    H     = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float32)
    p     = H @ n.T
    alpha = p[0].std() / (p[1].std() + 1e-8)
    return p[0] - alpha * p[1]


def extract_rppg(rgb_buffer, fps):
    rgb  = detrend(np.array(rgb_buffer, dtype=np.float32), axis=0)
    s    = chrom(rgb) + pos(rgb)
    return _bandpass(s / (s.std() + 1e-8), fps)
