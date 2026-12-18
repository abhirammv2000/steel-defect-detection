"""Train the U-Net (ResNet18 encoder, ImageNet-pretrained) on the fixed split.

Every image is used, clean ones included, at the native 256x1600 resolution.
The epoch kept is the one with the best validation Kaggle Dice after the
minimum-area filter is tuned on validation; test is not looked at here (training/evaluate.py scores it once).

    python -m training.split                  # once, writes models/split.json
    python -m training.train --epochs 20      # GPU if there is one
"""
import argparse
import json
import platform
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.dataset import SteelDefectDataset, load_all_images
from app.postprocess import pair_counts, score, tune_min_area
from app.predictor import build_unet


def soft_dice_loss(logits, target, eps=1.0):
    # per class over the whole batch: most (image, class) pairs are empty, and a
    # per-pair soft Dice on an empty pair is stuck near 1 whatever the model does
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(0, 2, 3))
    union = prob.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def rows_for(all_rows, names, limit=None):
    keep = set(names[:limit] if limit else names)
    return all_rows[all_rows["ImageId"].isin(keep)]


def validate(model, loader, device, amp) -> tuple[dict, dict]:
    """Scores without and with the minimum areas tuned on these counts.

    The epoch is chosen on the tuned score, because that is how the model is used.
    Without it, every gain in recall also adds small false blobs on clean sheets
    and the raw score falls, so the earliest, most timid epoch would be kept.
    """
    model.eval()
    counts = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        for images, masks in loader:
            probs = torch.sigmoid(model(images.to(device)).float()).cpu().numpy()
            for p, m in zip(probs, masks.numpy()):
                counts.append(pair_counts(p, m, 0.5))
    counts = np.stack(counts)
    min_area = tune_min_area(counts)
    return score(counts, [0, 0, 0, 0]), score(counts, min_area) | {"min_area": min_area}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="severstal-steel-defect-detection/train.csv")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--split", default="models/split.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resize", type=int, nargs=2, default=[256, 1600], metavar=("H", "W"))
    parser.add_argument("--limit", type=int, default=None, help="images per split, for a smoke test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="models/steel_defect_unet.pt")
    parser.add_argument("--run-output", default="models/training_run.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    split = json.load(open(args.split))
    rows = load_all_images(args.csv, args.images_dir)
    resize = tuple(args.resize)
    train_ds = SteelDefectDataset(rows_for(rows, split["train"], args.limit), args.images_dir, resize, augment=True)
    val_ds = SteelDefectDataset(rows_for(rows, split["val"], args.limit), args.images_dir, resize)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} resize={resize}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=amp, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=amp, persistent_workers=args.workers > 0)

    model = build_unet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    bce = nn.BCEWithLogitsLoss()

    history, best_dice, best_epoch = [], -1.0, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for images, masks in train_loader:
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(images)
            logits = logits.float()
            loss = bce(logits, masks) + soft_dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * images.size(0)
        val, tuned = validate(model, val_loader, device, amp)
        seconds = time.time() - t0
        history.append({"epoch": epoch, "train_loss": total / (len(train_loader) * args.batch_size),
                        "val_kaggle_dice": val["kaggle_dice"], "val_defect_dice": val["defect_dice"],
                        "val_tuned_kaggle_dice": tuned["kaggle_dice"], "val_tuned_defect_dice": tuned["defect_dice"],
                        "val_tuned_min_area": tuned["min_area"],
                        "epoch_seconds": seconds})
        print(f"epoch {epoch}/{args.epochs} loss={history[-1]['train_loss']:.4f} "
              f"val_kaggle_dice={val['kaggle_dice']:.4f} tuned={tuned['kaggle_dice']:.4f} "
              f"val_defect_dice={val['defect_dice']:.4f} tuned={tuned['defect_dice']:.4f} "
              f"({seconds:.0f}s)", flush=True)
        if tuned["kaggle_dice"] > best_dice:
            best_dice, best_epoch = tuned["kaggle_dice"], epoch
            torch.save(model.state_dict(), args.output)

    run = {
        "train_images": len(train_ds), "val_images": len(val_ds), "epochs": args.epochs,
        "best_epoch": best_epoch, "best_val_tuned_kaggle_dice": best_dice,
        "batch_size": args.batch_size, "lr": args.lr, "resize": list(resize), "encoder": "resnet18",
        "device": torch.cuda.get_device_name(0) if amp else platform.processor() or "cpu",
        "torch": torch.__version__, "total_training_seconds": time.time() - started, "history": history,
    }
    with open(args.run_output, "w") as f:
        json.dump(run, f, indent=2)
    print(f"best epoch {best_epoch}, val Kaggle Dice {best_dice:.4f}, saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
