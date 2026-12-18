"""Image loading and preprocessing shared by training and serving.

Only numpy and OpenCV, so the inference image and edge boxes need no PyTorch.
Training imports the same functions, so what the model sees in production is
exactly what it saw in training.
"""
import cv2
import numpy as np

from app.rle import IMG_HEIGHT, IMG_WIDTH

NUM_CLASSES = 4
NATIVE_SIZE = (IMG_HEIGHT, IMG_WIDTH)  # (H, W) = (256, 1600)
TRAIN_RESIZE = NATIVE_SIZE


def preprocess(image_rgb: np.ndarray, resize: tuple[int, int] = TRAIN_RESIZE) -> np.ndarray:
    """RGB uint8 HWC image to the float32 CHW array the model takes."""
    if image_rgb.shape[:2] != tuple(resize):
        image_rgb = cv2.resize(image_rgb, (resize[1], resize[0]))  # cv2 takes (W, H)
    return np.transpose(image_rgb.astype(np.float32) / 255.0, (2, 0, 1))


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
