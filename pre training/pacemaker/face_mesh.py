import cv2


class FaceMesh:
    def __init__(self):
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def landmarks(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, w, h = faces[0]
        return [
            (int(x + 0.25 * w), int(y + 0.12 * h)),
            (int(x + 0.75 * w), int(y + 0.12 * h)),
            (int(x + 0.75 * w), int(y + 0.30 * h)),
            (int(x + 0.25 * w), int(y + 0.30 * h)),
            (int(x + 0.15 * w), int(y + 0.50 * h)),
            (int(x + 0.40 * w), int(y + 0.50 * h)),
            (int(x + 0.40 * w), int(y + 0.72 * h)),
            (int(x + 0.15 * w), int(y + 0.72 * h)),
            (int(x + 0.60 * w), int(y + 0.50 * h)),
            (int(x + 0.85 * w), int(y + 0.50 * h)),
            (int(x + 0.85 * w), int(y + 0.72 * h)),
            (int(x + 0.60 * w), int(y + 0.72 * h)),
        ]

    def close(self):
        pass
