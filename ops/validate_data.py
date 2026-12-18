"""Check the dataset before anything trains on it, and fingerprint it.

Fails the pipeline on anything that would silently corrupt training:
  - train.csv columns, class ids 1 to 4, no duplicate (image, class) rows
  - every RLE: pairs of positive integers, runs inside the 256x1600 image,
    starts strictly increasing (overlapping runs mean a bad export)
  - every annotated image exists
  - every image decodes and is 256x1600x3 (a truncated JPEG can decode to garbage
    shapes, or fail only inside a DataLoader worker hours into a run)

The fingerprint is a sha256 over train.csv and every image's name and bytes.
It goes into the experiment record, so a model can always be traced to the
exact data it was trained on.

    python -m ops.validate_data --out models/data_report.json
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import pandas as pd

from app.rle import IMG_HEIGHT, IMG_WIDTH

PIXELS = IMG_HEIGHT * IMG_WIDTH


def check_rle(rle: str) -> str | None:
    parts = str(rle).split()
    if not parts or len(parts) % 2:
        return "odd number of values"
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return "non-integer value"
    starts, lengths = nums[0::2], nums[1::2]
    if min(starts) < 1 or min(lengths) < 1:
        return "start or length below 1"
    if any(b <= a for a, b in zip(starts, starts[1:])):
        return "starts not increasing"
    if any(s + run - 1 > PIXELS for s, run in zip(starts, lengths)):
        return "run past the end of the image"
    if any(s + run > n for s, run, n in zip(starts, lengths, starts[1:])):
        return "overlapping runs"
    return None


def check_image(path: str) -> str | None:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return "does not decode"
    if image.shape != (IMG_HEIGHT, IMG_WIDTH, 3):
        return f"shape {image.shape}"
    return None


def fingerprint(csv_path: str, images_dir: str, names: list[str]) -> str:
    digest = hashlib.sha256()
    with open(csv_path, "rb") as f:
        digest.update(f.read())
    for name in names:
        digest.update(name.encode())
        with open(os.path.join(images_dir, name), "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def validate(csv_path: str, images_dir: str, workers: int = 8) -> dict:
    problems = []
    df = pd.read_csv(csv_path)
    if list(df.columns) != ["ImageId", "ClassId", "EncodedPixels"]:
        problems.append(f"train.csv columns are {list(df.columns)}")
        return {"ok": False, "problems": problems}

    bad_class = df[~df["ClassId"].isin([1, 2, 3, 4])]
    problems += [f"{r.ImageId}: class {r.ClassId}" for r in bad_class.itertuples()]
    dupes = df[df.duplicated(["ImageId", "ClassId"], keep=False)]
    problems += [f"{r.ImageId}: duplicate class {r.ClassId}" for r in dupes.itertuples()]
    for r in df.itertuples():
        reason = check_rle(r.EncodedPixels)
        if reason:
            problems.append(f"{r.ImageId} class {r.ClassId}: {reason}")

    names = sorted(n for n in os.listdir(images_dir) if n.endswith(".jpg"))
    present = set(names)
    problems += [f"{n}: annotated but missing" for n in sorted(set(df["ImageId"]) - present)]

    with ThreadPoolExecutor(workers) as pool:
        for name, reason in zip(names, pool.map(lambda n: check_image(os.path.join(images_dir, n)), names)):
            if reason:
                problems.append(f"{name}: {reason}")

    annotated = set(df["ImageId"])
    return {
        "ok": not problems,
        "problems": problems[:100],
        "problem_count": len(problems),
        "images": len(names),
        "images_with_defects": len(annotated & present),
        "clean_images": len(present - annotated),
        "masks_per_class": {int(k): int(v) for k, v in df["ClassId"].value_counts().sort_index().items()},
        "fingerprint": fingerprint(csv_path, images_dir, names),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="severstal-steel-defect-detection/train.csv")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--out", default="models/data_report.json")
    args = parser.parse_args()
    report = validate(args.csv, args.images_dir)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=2))
    if not report["ok"]:
        raise SystemExit(f"data validation failed: {report['problem_count']} problems, see {args.out}")


if __name__ == "__main__":
    main()
