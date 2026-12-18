"""Score a model on the fixed split: tune post-processing on validation, then
score test once with it.

The same code scores the PyTorch weights and the ONNX exports, so "the int8
model loses X Dice" compares like with like.

    python -m training.evaluate --backend torch --model models/steel_defect_unet.pt --out models/eval_torch.json
    python -m training.evaluate --backend onnx  --model models/unet_int8.onnx      --out models/eval_int8.json
"""
import argparse
import json
import os
import time

import numpy as np
from torch.utils.data import DataLoader

from app.dataset import SteelDefectDataset, decode_masks, load_all_images, preprocess, read_rgb
from app.postprocess import pair_counts, score, tune_min_area
from app.predictor import OnnxPredictor, TorchPredictor
from ops.drift import perturb

THRESHOLD = 0.5


class PerturbedDataset(SteelDefectDataset):
    """The same images with a simulated camera fault applied before preprocessing."""

    def __init__(self, rows, images_dir, resize, kind):
        super().__init__(rows, images_dir, resize)
        self.kind = kind

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        image = perturb(read_rgb(os.path.join(self.images_dir, row["ImageId"])), self.kind)
        return preprocess(image, self.resize), decode_masks(row["annotations"], self.resize)


def collect(predictor, rows, images_dir, resize, batch_size, workers, kind="none"):
    dataset = (SteelDefectDataset(rows, images_dir, resize) if kind == "none"
               else PerturbedDataset(rows, images_dir, resize, kind))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    counts, started = [], time.time()
    for images, masks in loader:
        probs = predictor.predict(images.numpy())
        counts += [pair_counts(p, m, THRESHOLD) for p, m in zip(probs, masks.numpy())]
    return np.stack(counts), time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["torch", "onnx"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu", help="torch backend only")
    parser.add_argument("--csv", default="severstal-steel-defect-detection/train.csv")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--split", default="models/split.json")
    parser.add_argument("--resize", type=int, nargs=2, default=[256, 1600])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--perturb", choices=["none", "dark", "blur"], default="none",
                        help="score test under a simulated camera fault, post-processing still tuned on clean val")
    parser.add_argument("--reuse-val", default=None,
                        help="take min_area and the clean val score from an earlier result of the same model")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    predictor = TorchPredictor(args.model, args.device) if args.backend == "torch" else OnnxPredictor(args.model)
    split = json.load(open(args.split))
    rows = load_all_images(args.csv, args.images_dir)

    def part(name):
        names = split[name][:args.limit] if args.limit else split[name]
        return rows[rows["ImageId"].isin(set(names))]

    resize = tuple(args.resize)
    if args.reuse_val:
        earlier = json.load(open(args.reuse_val))
        if earlier["model"] != os.path.basename(args.model):
            raise SystemExit(f"{args.reuse_val} scored {earlier['model']}, not {os.path.basename(args.model)}")
        min_area, val = earlier["min_area"], earlier["val"]
    else:
        val_counts, _ = collect(predictor, part("val"), args.images_dir, resize, args.batch_size, args.workers)
        min_area, val = tune_min_area(val_counts), None
    test_counts, seconds = collect(predictor, part("test"), args.images_dir, resize, args.batch_size, args.workers,
                                   args.perturb)

    result = {
        "backend": args.backend, "model": os.path.basename(args.model), "perturb": args.perturb,
        "model_bytes": os.path.getsize(args.model), "threshold": THRESHOLD, "min_area": min_area,
        "val": val or score(val_counts, min_area), "val_reused_from": args.reuse_val,
        "test": score(test_counts, min_area),
        "test_without_min_area": score(test_counts, [0, 0, 0, 0]),
        "test_seconds": seconds, "test_images_per_second": len(test_counts) / seconds,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    t = result["test"]
    print(f"{args.backend}: test Kaggle Dice {t['kaggle_dice']:.4f}, defect Dice {t['defect_dice']:.4f}, "
          f"defect_present precision {t['defect_present']['precision']:.3f} "
          f"recall {t['defect_present']['recall']:.3f}, "
          f"min_area {min_area}, {result['test_images_per_second']:.1f} img/s")


if __name__ == "__main__":
    main()
