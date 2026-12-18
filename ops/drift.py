"""Input drift: is the camera still seeing what the model was trained on?

Labels arrive late or never in production, so the check works on the images
alone. Three cheap statistics per image (brightness, contrast, sharpness) are
compared with the training images using the population stability index (PSI)
over ten quantile bins of the training distribution:

    PSI < 0.1    stable
    0.1 - 0.25   moderate shift, look at it
    > 0.25       drift: alert

A darker lens, a dirty cover or a focus change moves these before anyone sees
the masks get worse. The service also reports the share of images it calls
defective, which moves when the model's behaviour changes for any reason.

    python -m ops.drift reference --out models/drift_reference.json
    python -m ops.drift check --images some/folder [--perturb dark]
    python -m ops.drift check --split-part test --perturb blur
"""
import argparse
import json
import os
from collections import deque

import cv2
import numpy as np

STATS = ("brightness", "contrast", "sharpness")
BINS = 10
ALERT = 0.25
EPS = 1e-4


def image_stats(image_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        # log, because Laplacian variance spans orders of magnitude between sharp and blurred
        "sharpness": float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())),
    }


def perturb(image_rgb: np.ndarray, kind: str) -> np.ndarray:
    """Simulated camera faults for testing the check: a dimmer scene and an out-of-focus lens."""
    if kind == "dark":
        return (image_rgb.astype(np.float32) * 0.6).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(image_rgb, (0, 0), sigmaX=3)
    return image_rgb


def build_reference(stats: list[dict]) -> dict:
    ref = {}
    for name in STATS:
        values = np.array([s[name] for s in stats])
        edges = np.quantile(values, np.linspace(0, 1, BINS + 1))[1:-1]
        ref[name] = {"edges": edges.tolist(), "expected": _proportions(values, edges).tolist(),
                     "mean": float(values.mean())}
    return {"images": len(stats), "stats": ref}


def _proportions(values: np.ndarray, edges) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compare(reference: dict, stats: list[dict]) -> dict:
    out = {}
    for name in STATS:
        ref = reference["stats"][name]
        values = np.array([s[name] for s in stats])
        out[name] = {"psi": psi(ref["expected"], _proportions(values, ref["edges"])),
                     "mean": float(values.mean()), "reference_mean": ref["mean"]}
    out["drift"] = any(v["psi"] > ALERT for k, v in out.items() if k in STATS)
    return out


class DriftMonitor:
    """Rolling window of recent images, for the service. Not thread-safe on its own; the API holds a lock."""

    # PSI over a small sample is noisy. On clean test images, 68% of random
    # 50-image windows crossed 0.25 and 0 of 300 200-image windows did, so by
    # default nothing is reported until the window is full.
    def __init__(self, reference: dict, window: int = 200, min_images: int | None = None):
        self.reference = reference
        self.window = deque(maxlen=window)
        self.defects = deque(maxlen=window)
        self.min_images = window if min_images is None else min_images

    def add(self, stats: dict, defect_present: bool) -> None:
        self.window.append(stats)
        self.defects.append(defect_present)

    def report(self) -> dict | None:
        if len(self.window) < self.min_images:
            return None
        out = compare(self.reference, list(self.window))
        out["defect_rate"] = float(np.mean(self.defects))
        out["images"] = len(self.window)
        return out


def _stats_for(paths, kind="none"):
    from app.image import read_rgb
    return [image_stats(perturb(read_rgb(p), kind)) for p in paths]


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--split", default="models/split.json")
    r.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    r.add_argument("--n", type=int, default=2000)
    r.add_argument("--out", default="models/drift_reference.json")
    c = sub.add_parser("check")
    c.add_argument("--images", nargs="+", help="image files, or one folder")
    c.add_argument("--split-part", choices=["train", "val", "test"], help="instead of --images, a part of the split")
    c.add_argument("--split", default="models/split.json")
    c.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    c.add_argument("--reference", default="models/drift_reference.json")
    c.add_argument("--perturb", choices=["none", "dark", "blur"], default="none")
    args = parser.parse_args()

    if args.cmd == "reference":
        train = json.load(open(args.split))["train"]
        picks = np.random.default_rng(0).choice(len(train), size=min(args.n, len(train)), replace=False)
        ref = build_reference(_stats_for([os.path.join(args.images_dir, train[i]) for i in sorted(picks)]))
        with open(args.out, "w") as f:
            json.dump(ref, f, indent=2)
        print(f"reference from {ref['images']} training images -> {args.out}")
    else:
        if args.split_part:
            paths = [os.path.join(args.images_dir, n) for n in json.load(open(args.split))[args.split_part]]
        elif args.images:
            paths = args.images
        else:
            parser.error("check needs --images or --split-part")
        if len(paths) == 1 and os.path.isdir(paths[0]):
            paths = [os.path.join(paths[0], n) for n in sorted(os.listdir(paths[0])) if n.endswith(".jpg")]
        result = compare(json.load(open(args.reference)), _stats_for(paths, args.perturb))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
