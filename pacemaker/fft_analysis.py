import numpy as np

LOW  = 0.75
HIGH = 2.5


def analyze(rppg, fps):
    freqs    = np.fft.rfftfreq(len(rppg), d=1.0 / fps)
    spectrum = np.abs(np.fft.rfft(rppg))

    band      = (freqs >= LOW) & (freqs <= HIGH)
    peak_freq = freqs[band][np.argmax(spectrum[band])] if band.any() else 0.0
    bpm       = peak_freq * 60.0

    cardiac   = spectrum[band].mean()   if  band.any()  else 0.0
    noise     = spectrum[~band].mean()  if (~band).any() else 1.0
    snr       = cardiac / (noise + 1e-8)

    return bpm, snr, spectrum, freqs
