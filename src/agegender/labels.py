from __future__ import annotations

from typing import List, Tuple

# Age bins are inclusive ranges: (low, high)
AGE_BINS: List[Tuple[int, int]] = [
    (0, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
    (61, 80),
    (81, 116),
]

AGE_BIN_LABELS: List[str] = [
    "0–10",
    "11–20",
    "21–30",
    "31–40",
    "41–50",
    "51–60",
    "61–80",
    "81+",
]

N_AGE_CLASSES: int = len(AGE_BINS)


def age_to_bin_idx(age: int) -> int:
    for i, (lo, hi) in enumerate(AGE_BINS):
        if lo <= age <= hi:
            return i
    return len(AGE_BINS) - 1


def bin_idx_to_label(idx: int) -> str:
    if 0 <= idx < len(AGE_BIN_LABELS):
        return AGE_BIN_LABELS[idx]
    return AGE_BIN_LABELS[-1]
