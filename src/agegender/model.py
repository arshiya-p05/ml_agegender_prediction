from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv


class AgeGenderMobileNet(nn.Module):
    """
    MobileNetV2 backbone with two heads:
    - gender: 2 classes
    - age: N classes (age bins)
    """

    def __init__(self, n_age_classes: int, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        # Handle torchvision API variations
        try:
            from torchvision.models import mobilenet_v2, MobileNet_V2_Weights  # type: ignore

            weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = mobilenet_v2(weights=weights)
        except Exception:
            backbone = tv.mobilenet_v2(pretrained=pretrained)  # type: ignore[arg-type]

        in_features = backbone.classifier[1].in_features  # last linear in mobilenet_v2
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        self.gender_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 2),
        )
        self.age_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, n_age_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        gender_logits = self.gender_head(feats)
        age_logits = self.age_head(feats)
        return {"gender_logits": gender_logits, "age_logits": age_logits}

    @torch.inference_mode()
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.eval()
        out = self.forward(x)
        gender_probs = torch.softmax(out["gender_logits"], dim=1)
        age_probs = torch.softmax(out["age_logits"], dim=1)
        return {"gender_probs": gender_probs, "age_probs": age_probs}

    @staticmethod
    def load_from_checkpoint(checkpoint_path: str | Path, n_age_classes: int | None = None, device: str = "cpu") -> "AgeGenderMobileNet":
        ckpt = torch.load(str(checkpoint_path), map_location=device)
        cfg = ckpt.get("config", {})
        n_age = n_age_classes if n_age_classes is not None else int(cfg.get("n_age_classes", 8))
        model = AgeGenderMobileNet(n_age_classes=n_age, pretrained=False)
        model.load_state_dict(ckpt["model_state"])  # type: ignore[index]
        model.to(device).eval()
        return model
