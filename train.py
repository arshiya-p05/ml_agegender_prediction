from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

import sys
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from agegender.model import AgeGenderMobileNet
from agegender.data import create_dataloaders, IndexSubset, DataLoaders
from agegender.labels import N_AGE_CLASSES, AGE_BINS


def set_seed(seed: int = 42):
    import random, os
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def evaluate(model: AgeGenderMobileNet, loader, device: str) -> Tuple[float, float, float]:
    model.eval()
    total = 0
    loss_meter = 0.0
    gender_correct = 0
    age_correct = 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for imgs, genders, age_bins in loader:
            imgs = imgs.to(device)
            genders = genders.to(device)
            age_bins = age_bins.to(device)

            out = model(imgs)
            g_logits = out["gender_logits"]
            a_logits = out["age_logits"]
            loss = ce(g_logits, genders) + ce(a_logits, age_bins)
            loss_meter += float(loss.item())

            g_pred = g_logits.argmax(dim=1)
            a_pred = a_logits.argmax(dim=1)
            gender_correct += int((g_pred == genders).sum().item())
            age_correct += int((a_pred == age_bins).sum().item())
            total += imgs.size(0)
    return (
        loss_meter / max(1, total),
        gender_correct / max(1, total),
        age_correct / max(1, total),
    )


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    print(f"Using device: {device}")

    dls = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed,
        image_size=args.image_size,
    )

    # Optional: shrink training set for faster runs, favouring youth ages
    if getattr(args, "max_train_samples", 0) and int(args.max_train_samples) > 0:
        try:
            train_subset = dls.train.dataset  # IndexSubset
            base = getattr(train_subset, 'base', None)
            idxs = getattr(train_subset, 'idxs', None)
            if base is not None and idxs is not None and hasattr(base, 'items'):
                youth_age = int(getattr(args, 'youth_max_age', 12))
                youth_frac = float(getattr(args, 'youth_fraction', 0.5))
                rng = np.random.default_rng(args.seed)
                youth_idxs = [i for i in idxs if base.items[i][1] <= youth_age]
                other_idxs = [i for i in idxs if base.items[i][1] > youth_age]
                ny = min(len(youth_idxs), int(args.max_train_samples * youth_frac))
                no = min(len(other_idxs), int(args.max_train_samples) - ny)
                sel_y = rng.choice(youth_idxs, size=ny, replace=len(youth_idxs) < ny).tolist() if ny > 0 else []
                sel_o = rng.choice(other_idxs, size=no, replace=len(other_idxs) < no).tolist() if no > 0 else []
                sel = sel_y + sel_o
                rng.shuffle(sel)
                small_train_ds = IndexSubset(base, sel)
                from torch.utils.data import DataLoader  # local import
                dls = DataLoaders(
                    train=DataLoader(small_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True),
                    val=dls.val,
                )
                print(f"Using subset for training: {len(sel)} samples (youth {ny}, other {no}).")
        except Exception as e:
            print(f"[WARN] Failed to build subset training set: {e}")

    model = AgeGenderMobileNet(n_age_classes=N_AGE_CLASSES, pretrained=bool(args.pretrained)).to(device)
    # Optional resume from checkpoint (weights only)
    if getattr(args, "resume_from", None):
        try:
            ckpt_path = Path(args.resume_from)
            if ckpt_path.exists():
                ckpt = torch.load(str(ckpt_path), map_location=device)
                state = ckpt.get("model_state", ckpt)
                model.load_state_dict(state)
                print(f"Resumed weights from {ckpt_path}")
        except Exception as e:
            print(f"[WARN] Failed to resume from {args.resume_from}: {e}")

    # Optionally freeze backbone at start; can unfreeze later
    if args.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        print("Backbone frozen; training heads only.")

    # Build age class weights from training subset to emphasize youth bins
    age_counts = np.zeros((N_AGE_CLASSES,), dtype=np.int64)
    try:
        train_subset = dls.train.dataset  # _Subset with attributes 'base' and 'idxs'
        base = getattr(train_subset, 'base', None)
        idxs = getattr(train_subset, 'idxs', None)
        if base is not None and idxs is not None and hasattr(base, 'items'):
            # base.items: List[Tuple[Path, age, gender]]
            for i in idxs:
                _, age, _ = base.items[i]
                # map to bins using AGE_BINS
                bin_idx = 0
                for bi, (lo, hi) in enumerate(AGE_BINS):
                    if lo <= age <= hi:
                        bin_idx = bi
                        break
                age_counts[bin_idx] += 1
    except Exception:
        pass
    # Avoid zeros and compute inverse-frequency weights
    age_counts = np.maximum(age_counts, 1)
    inv = 1.0 / age_counts.astype(np.float32)
    inv = inv / float(inv.mean())
    # Extra emphasis for bins where upper bound <= 20 (youth)
    youth_mask = np.array([1.3 if hi <= 20 else 1.0 for (lo, hi) in AGE_BINS], dtype=np.float32)
    age_weights = torch.tensor(inv * youth_mask, dtype=torch.float32, device=device)

    # Build optimizer with separate LRs for heads vs backbone
    heads_params = list(model.gender_head.parameters()) + list(model.age_head.parameters())
    backbone_params = list(model.backbone.parameters())
    optimizer = AdamW(
        [
            {"params": heads_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.backbone_lr},
        ],
        weight_decay=1e-4,
    )
    steps_per_epoch = max(1, len(dls.train))
    total_steps = steps_per_epoch * args.epochs
    scheduler = OneCycleLR(optimizer, max_lr=[args.lr, args.backbone_lr], total_steps=total_steps)

    ce_gender = nn.CrossEntropyLoss(label_smoothing=float(getattr(args, "gender_label_smoothing", 0.0)))
    ce_age = nn.CrossEntropyLoss(weight=age_weights, label_smoothing=float(getattr(args, "age_label_smoothing", 0.05)))

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []
    no_improve = 0

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Optional unfreeze after N epochs (start unfreezing at epoch == unfreeze_after+1)
        if args.freeze_backbone and int(getattr(args, "unfreeze_after", 0)) > 0 and epoch == int(args.unfreeze_after) + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True
            print("Backbone unfrozen for fine-tuning.")
        pbar = tqdm(dls.train, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, genders, age_bins in pbar:
            imgs = imgs.to(device)
            genders = genders.to(device)
            age_bins = age_bins.to(device)

            out = model(imgs)
            g_logits = out["gender_logits"]
            a_logits = out["age_logits"]
            loss = ce_gender(g_logits, genders) + ce_age(a_logits, age_bins)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_loss, val_gacc, val_aacc = evaluate(model, dls.val, device)
        print(f"Val: loss={val_loss:.4f} | GenderAcc={val_gacc:.3f} | AgeAcc={val_aacc:.3f}")
        history.append({
            "epoch": epoch,
            "val_loss": val_loss,
            "val_gender_acc": val_gacc,
            "val_age_acc": val_aacc,
        })

        ckpt = {
            "model_state": model.state_dict(),
            "config": {
                "n_age_classes": N_AGE_CLASSES,
                "image_size": args.image_size,
                "pretrained": int(args.pretrained),
                "freeze_backbone": bool(args.freeze_backbone),
            },
            "epoch": epoch,
            "history": history,
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
            torch.save(ckpt, ckpt_dir / "best.pt")
            print("Saved new best checkpoint.")
        else:
            no_improve += 1
            if getattr(args, "patience", 0) and no_improve >= int(args.patience):
                print("Early stopping triggered: no validation improvement.")
                break

    with open(ckpt_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--pretrained", type=int, default=1)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--youth-max-age", type=int, default=12)
    parser.add_argument("--youth-fraction", type=float, default=0.5)
    parser.add_argument("--unfreeze-after", type=int, default=0)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--age-label-smoothing", type=float, default=0.05)
    parser.add_argument("--gender-label-smoothing", type=float, default=0.0)
    parser.add_argument("--resume-from", type=str, default="")
    args = parser.parse_args()

    train(args)
