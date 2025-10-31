from __future__ import annotations

from typing import Dict

import numpy as np
from PIL import Image

from .labels import AGE_BINS, AGE_BIN_LABELS


def _age_to_probs(age: float, sigma: float = 7.0) -> np.ndarray:
    mids = np.array([0.5 * (lo + hi) for (lo, hi) in AGE_BINS], dtype=np.float32)
    sigma = float(max(2.0, min(20.0, sigma)))
    w = np.exp(-0.5 * ((mids - float(age)) / sigma) ** 2)
    if float(w.sum()) <= 1e-8:
        w = np.ones_like(mids)
    return (w / float(w.sum())).astype(np.float32)


class DeepFacePredictor:
    def __init__(self):
        try:
            from deepface import DeepFace  # type: ignore
        except Exception as e:
            raise RuntimeError("DeepFace not installed. Please install 'deepface'.") from e
        self._df = DeepFace  # lazy reference

    def predict_image(self, img: Image.Image, calibrate: bool = True, smooth_sigma: float = 9.0) -> Dict:
        arr = np.array(img.convert("RGB"))
        arr_bgr = arr[:, :, ::-1]
        try:
            res = self._df.analyze(  # type: ignore[attr-defined]
                img_path=arr_bgr,
                actions=["age", "gender"],
                enforce_detection=False,
                detector_backend="retinaface",
                prog_bar=False,
            )
            # DeepFace may return a dict or list of dicts
            if isinstance(res, list):
                res = res[0]
        except Exception as e:
            # fallback: no detection
            res = {"age": 30, "dominant_gender": "Woman", "region": {"x": 0, "y": 0, "w": arr.shape[1], "h": arr.shape[0]}}

        age = float(res.get("age", 30.0))
        g = str(res.get("dominant_gender", "Woman")).lower()
        gender_label = "Male" if g.startswith("man") or g.startswith("male") else "Female"
        gender_probs = [0.5, 0.5]
        # bbox
        region = res.get("region", {}) or {}
        try:
            x1 = int(region.get("x", 0)); y1 = int(region.get("y", 0))
            w = int(region.get("w", arr.shape[1])); h = int(region.get("h", arr.shape[0]))
            bbox = [max(0, x1), max(0, y1), max(0, x1 + w), max(0, y1 + h)]
        except Exception:
            bbox = None

        # optional child-aware compression
        if calibrate:
            a = age
            if a <= 2:
                a = a * 0.5
            elif a <= 6:
                a = 2 + (a - 2) * 0.65
            elif a <= 12:
                a = 2 + (4 * 0.65) + (a - 6) * 0.8
            elif a <= 20:
                a = 2 + (4 * 0.65) + (6 * 0.8) + (a - 12) * 0.9
            age = max(0.0, min(116.0, a))

        age_probs_arr = _age_to_probs(age, sigma=smooth_sigma)
        age_idx = int(np.argmax(age_probs_arr))

        return {
            "bbox": bbox,
            "gender_label": gender_label,
            "gender_probs": gender_probs,
            "age_label": AGE_BIN_LABELS[age_idx],
            "age_probs": age_probs_arr.tolist(),
        }
