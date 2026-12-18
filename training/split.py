"""Fixed train / validation / test split by image, saved to models/split.json.

Validation picks the epoch and tunes post-processing. Test is scored once per
model and is what the promotion gate compares, so both have to stay the same
images from model to model. Splitting is stratified on "has a defect" so each
part has the same share of clean sheets.

    python -m training.split
"""
import argparse
import json
import random

from app.dataset import load_all_images


def make_split(rows, seed: int = 42, val: float = 0.1, test: float = 0.1) -> dict:
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for has_defect in (True, False):
        names = sorted(r.ImageId for r in rows.itertuples() if bool(r.annotations) == has_defect)
        rng.shuffle(names)
        n_val, n_test = round(len(names) * val), round(len(names) * test)
        out["val"] += names[:n_val]
        out["test"] += names[n_val:n_val + n_test]
        out["train"] += names[n_val + n_test:]
    return {k: sorted(v) for k, v in out.items()} | {"seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="severstal-steel-defect-detection/train.csv")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--output", default="models/split.json")
    args = parser.parse_args()
    split = make_split(load_all_images(args.csv, args.images_dir))
    with open(args.output, "w") as f:
        json.dump(split, f)
    print({k: len(v) for k, v in split.items() if k != "seed"})


if __name__ == "__main__":
    main()
