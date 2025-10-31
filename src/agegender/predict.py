from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .model import AgeGenderMobileNet
from .labels import AGE_BIN_LABELS, AGE_BINS
from .face import detect_largest_face, crop_face

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_infer_transform(image_size: int = 224):
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class Predictor:
    def __init__(self, checkpoint_path: str | Path, device: Optional[str] = None, image_size: int = 224):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AgeGenderMobileNet.load_from_checkpoint(checkpoint_path, device=self.device)
        self.image_size = int(image_size)
        self.transform = get_infer_transform(image_size=self.image_size)

    @torch.inference_mode()
    def predict_image(self, img: Image.Image, calibrate: bool = False, pad: float = 0.2, calibrate_strength: float = 0.6, tta_flip: bool = True, tta_fivecrop: bool = True) -> Dict:
        img_rgb = np.array(img.convert("RGB"))
        bbox = detect_largest_face(img_rgb)
        if bbox is None:
            h, w = img_rgb.shape[:2]
            bbox = (0, 0, w, h)
        face_rgb = crop_face(img_rgb, bbox, pad=pad)
        if face_rgb.size == 0:
            face_rgb = img_rgb
        face_pil = Image.fromarray(face_rgb)
        # Build TTA samples
        samples: list[Image.Image] = []
        if tta_fivecrop:
            resized = T.Resize(256)(face_pil)
            crops = list(T.FiveCrop(self.image_size)(resized))  # tuple of 5 PIL Images
            samples.extend(crops)
            if tta_flip:
                samples.extend([c.transpose(Image.FLIP_LEFT_RIGHT) for c in crops])
        else:
            samples.append(face_pil)
            if tta_flip:
                samples.append(face_pil.transpose(Image.FLIP_LEFT_RIGHT))

        post = T.Compose([
            T.Resize(256),
            T.CenterCrop(self.image_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        batch = torch.stack([post(im) for im in samples], dim=0).to(self.device)
        out = self.model.predict(batch)
        gprob = out["gender_probs"].mean(dim=0).cpu().numpy()
        aprob = out["age_probs"].mean(dim=0).cpu().numpy()

        # Optional child-aware calibration: reweight younger bins if expected age is small
        if calibrate:
            mids = np.array([0.5 * (lo + hi) for (lo, hi) in AGE_BINS], dtype=np.float32)
            exp_age = float(np.sum(mids * aprob))
            if exp_age <= 30.0:
                # Stronger weight on youngest bins; gently taper off
                s = float(max(0.0, min(1.0, calibrate_strength)))
                base = np.array([1.0 + 0.8*s, 1.0 + 0.6*s, 1.0 + 0.4*s, 1.0 + 0.2*s], dtype=np.float32)
                tail = np.ones((max(0, len(AGE_BINS) - len(base)),), dtype=np.float32)
                weights = np.concatenate([base, tail], axis=0)
                aprob = aprob * weights
                s = float(np.sum(aprob)) + 1e-8
                aprob = aprob / s

        gender_idx = int(np.argmax(gprob))
        age_idx = int(np.argmax(aprob))
        x1, y1, x2, y2 = bbox
        return {
            "bbox": [int(x1), int(y1), int(x2), int(y2)] if bbox is not None else None,
            "gender_label": "Male" if gender_idx == 0 else "Female",
            "gender_probs": gprob.tolist(),
            "age_label": AGE_BIN_LABELS[age_idx],
            "age_probs": aprob.tolist(),
        }
