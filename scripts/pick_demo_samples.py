"""Copy a few held-out test images and their labels into a folder for the demo page.

The picks are fixed rules, not chosen for how well the model does on them: the
first test image (in split order) with only class 1, only class 2, only class 3,
only class 4, more than one class, and no defect.

    python -m scripts.pick_demo_samples demo
"""
import json
import os
import shutil
import sys

import pandas as pd

CSV = "severstal-steel-defect-detection/train.csv"
IMAGES = "severstal-steel-defect-detection/train_images"


def main(out: str) -> None:
    labels = pd.read_csv(CSV).groupby("ImageId").apply(
        lambda g: [[int(c), r] for c, r in zip(g["ClassId"], g["EncodedPixels"])], include_groups=False
    ).to_dict()
    wanted = {"class 1": lambda c: c == [1], "class 2": lambda c: c == [2], "class 3": lambda c: c == [3],
              "class 4": lambda c: c == [4], "several classes": lambda c: len(c) > 1, "no defect": lambda c: c == []}
    picks = []
    for name in json.load(open("models/split.json"))["test"]:
        classes = sorted(c for c, _ in labels.get(name, []))
        for kind, rule in list(wanted.items()):
            if rule(classes):
                picks.append({"name": name, "kind": kind, "labels": labels.get(name, [])})
                del wanted[kind]
        if not wanted:
            break
    os.makedirs(os.path.join(out, "samples"), exist_ok=True)
    order = ["class 1", "class 2", "class 3", "class 4", "several classes", "no defect"]
    picks.sort(key=lambda p: order.index(p["kind"]))
    for p in picks:
        shutil.copy(os.path.join(IMAGES, p["name"]), os.path.join(out, "samples", p["name"]))
    with open(os.path.join(out, "samples.json"), "w") as f:
        json.dump(picks, f, indent=2)
    print("\n".join(f"{p['kind']:16s} {p['name']}" for p in picks))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo")
