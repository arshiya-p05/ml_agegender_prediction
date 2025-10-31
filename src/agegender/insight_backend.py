from __future__ import annotations

from typing import Dict, Optional
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import AGE_BINS, AGE_BIN_LABELS


def _age_to_bin_idx(age: float) -> int:
    for i, (lo, hi) in enumerate(AGE_BINS):
        if lo <= age <= hi:
            return i
    return len(AGE_BINS) - 1


class InsightPredictor:
    """
    Zero-training predictor using InsightFace to get age (continuous) and gender (binary).
    Maps age to bins and produces a simple one-hot confidence for display.
    """

    def __init__(self, device: str = "cpu"):
        try:
            from insightface.app import FaceAnalysis  # type: ignore
        except Exception as e:
            raise RuntimeError("InsightFace not installed. Please install 'insightface' and 'onnxruntime'.") from e

        # prepare face analysis
        self.app = FaceAnalysis(name="buffalo_l")
        try:
            # try GPU (id 0) then fall back to CPU
            self.app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception:
            self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def predict_image(self, img: Image.Image, calibrate: bool = False, smooth_sigma: float = 7.0) -> Dict:
        arr = np.array(img.convert("RGB"))
        arr_bgr = arr[:, :, ::-1]
        faces = self.app.get(arr_bgr)
        if not faces:
            h, w = arr.shape[:2]
            bbox = None
            # default to whole image
            age = 30.0
            gender_idx = 1  # treat as female by default
        else:
            # pick largest face
            def _area(f):
                box = getattr(f, "bbox", None)
                if box is None:
                    return 0
                x1, y1, x2, y2 = box.astype(int).tolist()
                return max(0, x2 - x1) * max(0, y2 - y1)

            face = max(faces, key=_area)
            age = float(getattr(face, "age", 30.0))
            gender_idx = int(getattr(face, "gender", 1))  # 1=male,0=female
            try:
                x1, y1, x2, y2 = face.bbox.astype(int).tolist()
                bbox = [int(x1), int(y1), int(x2), int(y2)]
            except Exception:
                bbox = None

        # Child-aware calibration: compress ages under 20 downward
        if calibrate:
            a = age
            if a <= 2:
                a = a * 0.5
            elif a <= 6:
                a = 2 + (a - 2) * 0.65  # reduces 3–6
            elif a <= 12:
                a = 2 + (4 * 0.65) + (a - 6) * 0.8
            elif a <= 20:
                a = 2 + (4 * 0.65) + (6 * 0.8) + (a - 12) * 0.9
            age = max(0.0, min(116.0, a))

        # Build a smooth distribution over age bins using a Gaussian around the calibrated age
        mids = np.array([0.5 * (lo + hi) for (lo, hi) in AGE_BINS], dtype=np.float32)
        sigma = float(max(2.0, min(20.0, smooth_sigma)))  # clamp for stability
        weights = np.exp(-0.5 * ((mids - float(age)) / sigma) ** 2)
        if float(weights.sum()) <= 1e-8:
            weights = np.ones_like(mids)
        age_probs_arr = (weights / float(weights.sum())).astype(np.float32)
        age_bin = int(np.argmax(age_probs_arr))
        age_label = AGE_BIN_LABELS[age_bin]
        age_probs = age_probs_arr.tolist()

        gender_label = "Male" if gender_idx == 1 else "Female"
        gender_probs = [1.0, 0.0] if gender_idx == 1 else [0.0, 1.0]

        return {
            "bbox": bbox,
            "gender_label": gender_label,
            "gender_probs": gender_probs,
            "age_label": age_label,
            "age_probs": age_probs,
        }
