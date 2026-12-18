"""Loads Severstal's train.csv into per-image, multi-channel (4, H, W) targets,
one channel per defect class. The raw CSV has one row per ImageId+ClassId and
lists only images that have a defect, so images missing from it are clean.

Training on the defect images alone teaches the model that every sheet has a
defect. The service has to say "no defect" too, so load_all_images() includes
the clean ones with an empty annotation list.
"""
import os

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from app.image import NATIVE_SIZE, NUM_CLASSES, TRAIN_RESIZE, preprocess, read_rgb
from app.rle import IMG_HEIGHT, IMG_WIDTH, rle_decode


def load_annotations(csv_path: str) -> pd.DataFrame:
    """Group train.csv into one row per ImageId with a list of (class_id, rle) pairs."""
    df = pd.read_csv(csv_path)
    grouped = df.groupby("ImageId").apply(
        lambda g: list(zip(g["ClassId"], g["EncodedPixels"])), include_groups=False
    ).reset_index(name="annotations")
    return grouped


def load_all_images(csv_path: str, images_dir: str) -> pd.DataFrame:
    """Every image in images_dir, with its annotations, or [] when it has no defect."""
    annotated = load_annotations(csv_path).set_index("ImageId")["annotations"].to_dict()
    names = sorted(n for n in os.listdir(images_dir) if n.endswith(".jpg"))
    return pd.DataFrame({"ImageId": names, "annotations": [annotated.get(n, []) for n in names]})


def decode_masks(annotations, resize: tuple[int, int] = TRAIN_RESIZE) -> np.ndarray:
    mask = np.zeros((NUM_CLASSES, IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
    for class_id, rle in annotations:
        mask[class_id - 1] = rle_decode(rle, shape=(IMG_HEIGHT, IMG_WIDTH))
    if tuple(resize) == NATIVE_SIZE:
        return mask
    out = np.zeros((NUM_CLASSES, resize[0], resize[1]), dtype=np.float32)
    for c in range(NUM_CLASSES):
        out[c] = cv2.resize(mask[c], (resize[1], resize[0]), interpolation=cv2.INTER_NEAREST)
    return out


class SteelDefectDataset(Dataset):
    def __init__(self, annotations: pd.DataFrame, images_dir: str,
                 resize: tuple[int, int] = TRAIN_RESIZE, augment: bool = False):
        self.annotations = annotations.reset_index(drop=True)
        self.images_dir = images_dir
        self.resize = resize
        self.augment = augment

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        image = preprocess(read_rgb(os.path.join(self.images_dir, row["ImageId"])), self.resize)
        mask = decode_masks(row["annotations"], self.resize)
        if self.augment:
            # flips only: steel sheets have no "up" or "left", and anything heavier
            # would change the brightness statistics the drift check watches
            if np.random.rand() < 0.5:
                image, mask = image[:, :, ::-1], mask[:, :, ::-1]
            if np.random.rand() < 0.5:
                image, mask = image[:, ::-1, :], mask[:, ::-1, :]
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)
