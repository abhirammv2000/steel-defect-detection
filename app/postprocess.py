"""Turns per-class probabilities into masks, and scores masks against the truth.

Post-processing is a probability threshold plus a minimum area per class: a
predicted mask smaller than that is dropped. Small false blobs on a clean
sheet are the most common error, and on this dataset they cost more than they
earn. The minimum areas are tuned on the validation split (training/evaluate.py)
and stored with the model, so serving uses exactly what was measured.

Scores are kept as per-(image, class) pixel counts, so a different minimum area
can be scored without running the model again.
"""
import numpy as np

NUM_CLASSES = 4


def masks_from_probs(probs: np.ndarray, threshold: float, min_area: list[int]) -> np.ndarray:
    """probs (C, H, W) in [0, 1] -> boolean masks (C, H, W)."""
    masks = probs > threshold
    for c in range(masks.shape[0]):
        if masks[c].sum() < min_area[c]:
            masks[c] = False
    return masks


def pair_counts(probs: np.ndarray, truth: np.ndarray, threshold: float) -> np.ndarray:
    """Per class: predicted area, overlap, true area, max probability. Shape (C, 4)."""
    pred = probs > threshold
    true = truth > 0.5
    out = np.zeros((probs.shape[0], 4), dtype=np.float64)
    out[:, 0] = pred.sum(axis=(1, 2))
    out[:, 1] = (pred & true).sum(axis=(1, 2))
    out[:, 2] = true.sum(axis=(1, 2))
    out[:, 3] = probs.max(axis=(1, 2))
    return out


def score(counts: np.ndarray, min_area: list[int]) -> dict:
    """counts (N images, C, 4) from pair_counts. Returns the metrics as plain floats.

    kaggle_dice: the competition metric, mean Dice over every (image, class) pair,
      where an empty prediction for an empty truth scores 1. Mostly empty pairs, so
      it starts high.
    defect_dice: the same, only over pairs where the truth or the prediction has a
      defect. The harder number, and the one that says how good the masks are.
    """
    pred_area, inter, true_area = counts[..., 0].copy(), counts[..., 1].copy(), counts[..., 2]
    dropped = pred_area < np.asarray(min_area)[None, :]
    pred_area[dropped] = 0
    inter[dropped] = 0

    both_empty = (pred_area == 0) & (true_area == 0)
    dice = np.where(both_empty, 1.0, 2 * inter / np.maximum(pred_area + true_area, 1))
    active = ~both_empty

    pred_img = (pred_area > 0).any(axis=1)
    true_img = (true_area > 0).any(axis=1)
    tp = int((pred_img & true_img).sum())
    fp = int((pred_img & ~true_img).sum())
    fn = int((~pred_img & true_img).sum())
    tn = int((~pred_img & ~true_img).sum())

    return {
        "images": int(counts.shape[0]),
        "kaggle_dice": float(dice.mean()),
        "defect_dice": float(dice[active].mean()) if active.any() else 1.0,
        "kaggle_dice_per_class": [float(dice[:, c].mean()) for c in range(dice.shape[1])],
        "defect_present": {
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
    }


AREA_GRID = [0, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000]


def tune_min_area(counts: np.ndarray) -> list[int]:
    """Per class, the grid value that maximises that class's Kaggle Dice. Classes are independent."""
    best = []
    for c in range(counts.shape[1]):
        scores = []
        for area in AREA_GRID:
            min_area = [0] * counts.shape[1]
            min_area[c] = area
            scores.append(score(counts, min_area)["kaggle_dice_per_class"][c])
        best.append(AREA_GRID[int(np.argmax(scores))])
    return best
