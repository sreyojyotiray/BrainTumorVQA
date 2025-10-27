import numpy as np


def accuracy(preds: list[str], gts: list[str]) -> float:
    """
    Simple accuracy: fraction of predictions that match ground truth.
    """
    correct = sum(p == g for p, g in zip(preds, gts))
    return correct / max(1, len(gts))


def exact_match(preds: list[str], gts: list[str]) -> float:
    """
    Exact string match (case-insensitive, trimmed).
    """
    preds_norm = [p.strip().lower() for p in preds]
    gts_norm = [g.strip().lower() for g in gts]
    correct = sum(p == g for p, g in zip(preds_norm, gts_norm))
    return correct / max(1, len(gts))
