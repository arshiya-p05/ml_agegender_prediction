from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp  # type: ignore
    _HAS_MEDIAPIPE = True
except Exception:
    mp = None  # type: ignore
    _HAS_MEDIAPIPE = False


def detect_largest_face(image_rgb: np.ndarray, min_conf: float = 0.5) -> Optional[Tuple[int, int, int, int]]:
    """
    Detect the largest face in an RGB image.
    Returns bbox (x1, y1, x2, y2) in pixel coordinates, or None.
    Uses MediaPipe if available; falls back to OpenCV Haar cascade.
    """
    h, w, _ = image_rgb.shape

    # Try MediaPipe if available
    if _HAS_MEDIAPIPE:
        try:
            with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=min_conf) as fd:
                res = fd.process(image_rgb)
                bboxes = []
                if res.detections:
                    for det in res.detections:
                        rel = det.location_data.relative_bounding_box
                        x1 = max(0, int(rel.xmin * w))
                        y1 = max(0, int(rel.ymin * h))
                        x2 = min(w, int((rel.xmin + rel.width) * w))
                        y2 = min(h, int((rel.ymin + rel.height) * h))
                        if x2 > x1 and y2 > y1:
                            bboxes.append((x1, y1, x2, y2))
                if bboxes:
                    return max(bboxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        except Exception:
            pass

    # Fallback: OpenCV Haar cascade
    try:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            # faces as (x, y, w, h)
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            return (int(fx), int(fy), int(fx + fw), int(fy + fh))
    except Exception:
        pass

    return None


def crop_face(image_rgb: np.ndarray, bbox: Tuple[int, int, int, int], pad: float = 0.2) -> np.ndarray:
    """
    Crop face with optional padding (percentage of max side), clamp to image bounds.
    """
    h, w, _ = image_rgb.shape
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad_px = int(pad * max(bw, bh))
    x1 = max(0, x1 - pad_px)
    y1 = max(0, y1 - pad_px)
    x2 = min(w, x2 + pad_px)
    y2 = min(h, y2 + pad_px)
    return image_rgb[y2 if y1 > y2 else y1 : y2, x2 if x1 > x2 else x1 : x2]
