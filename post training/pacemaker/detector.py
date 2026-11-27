import cv2
import numpy as np
from .face_mesh         import FaceMesh
from .roi               import extract, FOREHEAD, CHEEK_L, CHEEK_R
from .signal_processing import extract_rppg
from .fft_analysis      import analyze
from .classifier        import classify

WINDOW = 10


def run(source=0):
    cap    = cv2.VideoCapture(source)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mesh   = FaceMesh()
    buffer = []
    status = "Calibrating..."

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        lm = mesh.landmarks(frame)
        if lm:
            for r in [FOREHEAD, CHEEK_L, CHEEK_R]:
                pts = np.array([lm[i] for i in r], np.int32)
                cv2.polylines(frame, [pts], True, (0, 255, 120), 1)

            rgb = extract(frame, lm)
            if rgb is not None:
                buffer.append(rgb)

        if len(buffer) >= int(fps * WINDOW):
            rppg         = extract_rppg(buffer, fps)
            bpm, snr, *_ = analyze(rppg, fps)
            label, _     = classify(bpm, snr)
            status       = f"{label} | {bpm:.1f} BPM | SNR: {snr:.2f}"
            print(status)
            buffer       = buffer[int(fps):]

        color = (0, 255, 0) if "REAL" in status else (0, 200, 255) if "Calibrating" in status else (0, 0, 255)
        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("PACEMAKER", frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    mesh.close()
    cv2.destroyAllWindows()
