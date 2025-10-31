from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image

from .labels import AGE_BINS, N_AGE_CLASSES, age_to_bin_idx

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_utk_filename(path: Path) -> Optional[Tuple[int, int]]:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    try:
        age = int(parts[0])
        gender = int(parts[1])
    except ValueError:
        return None
    if not (0 <= age <= 116):
        return None
    if gender not in (0, 1):
        return None
    return age, gender


class UTKFaceDataset(Dataset):
    def __init__(self, root_dir: str | Path, transform: Optional[Callable] = None, items: Optional[List[Tuple[Path, int, int]]] = None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        if items is None:
            exts = {".jpg", ".jpeg", ".png"}
            all_paths: List[Path] = []
            for p in self.root_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in exts:
                    all_paths.append(p)
            built: List[Tuple[Path, int, int]] = []
            for p in all_paths:
                parsed = parse_utk_filename(p)
                if parsed is None:
                    continue
                age, gender = parsed
                built.append((p, age, gender))
            if not built:
                raise RuntimeError(f"No valid UTKFace images found under {self.root_dir}")
            self.items = built
        else:
            if not items:
                raise RuntimeError(f"No valid UTKFace images found under {self.root_dir}")
            self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, age, gender = self.items[idx]
        img = Image.open(p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        age_bin = age_to_bin_idx(age)
        return img, torch.tensor(gender, dtype=torch.long), torch.tensor(age_bin, dtype=torch.long)


class IndexSubset(Dataset):
    """Top-level subset wrapper to be picklable on Windows for DataLoader workers."""
    def __init__(self, base: UTKFaceDataset, idxs: List[int]):
        self.base = base
        self.idxs = idxs
    def __len__(self):
        return len(self.idxs)
    def __getitem__(self, i):
        return self.base[self.idxs[i]]


def get_transforms(train: bool = True, image_size: int = 224) -> Callable:
    if train:
        return T.Compose([
            T.Resize(256),
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize(256),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 64,
    val_split: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
    image_size: int = 224,
) -> DataLoaders:
    rng = torch.Generator().manual_seed(seed)

    # Scan once for consistent splits
    ds_scan = UTKFaceDataset(data_dir, transform=None)
    items = ds_scan.items

    ds_train = UTKFaceDataset(data_dir, transform=get_transforms(train=True, image_size=image_size), items=items)
    ds_val = UTKFaceDataset(data_dir, transform=get_transforms(train=False, image_size=image_size), items=items)

    n = len(items)
    n_val = max(1, int(n * val_split))
    n_train = n - n_val

    idxs = torch.randperm(n, generator=rng).tolist()
    train_idxs = idxs[:n_train]
    val_idxs = idxs[n_train:]

    train_ds = IndexSubset(ds_train, train_idxs)
    val_ds = IndexSubset(ds_val, val_idxs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return DataLoaders(train=train_loader, val=val_loader)
