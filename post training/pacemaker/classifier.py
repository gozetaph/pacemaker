SNR_THRESHOLD = 2.0


def classify(bpm, snr):
    is_real = snr >= SNR_THRESHOLD and 45 <= bpm <= 150
    label   = "REAL" if is_real else "FAKE"
    return label, snr
