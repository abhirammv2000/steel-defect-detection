"""Export the trained PyTorch weights to ONNX, then to an int8 ONNX for CPU and edge use.

int8 uses static quantization: weights per channel, activations with ranges
measured on calibration images from the training split (never val or test,
which score the result). Both files are then scored by training/evaluate.py,
so the accuracy cost of int8 is measured, not assumed.

    python -m ops.export --weights models/steel_defect_unet.pt --out-dir models/export
"""
import argparse
import json
import os

import numpy as np
import torch

from app.dataset import TRAIN_RESIZE, preprocess, read_rgb
from app.predictor import build_unet


def export_fp32(weights: str, path: str, resize=TRAIN_RESIZE) -> None:
    model = build_unet()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    dummy = torch.zeros(1, 3, *resize)
    torch.onnx.export(model, dummy, path, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)


class CalibrationReader:
    def __init__(self, paths, resize=TRAIN_RESIZE):
        self.batches = iter([{"image": preprocess(read_rgb(p), resize)[None]} for p in paths])

    def get_next(self):
        return next(self.batches, None)


def export_int8(fp32_path: str, path: str, calibration_paths) -> None:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = path.replace(".onnx", "_prep.onnx")
    quant_pre_process(fp32_path, prepared)
    quantize_static(prepared, path, CalibrationReader(calibration_paths),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    os.remove(prepared)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/steel_defect_unet.pt")
    parser.add_argument("--out-dir", default="models/export")
    parser.add_argument("--split", default="models/split.json")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--calibration-images", type=int, default=64)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fp32 = os.path.join(args.out_dir, "unet_fp32.onnx")
    int8 = os.path.join(args.out_dir, "unet_int8.onnx")
    export_fp32(args.weights, fp32)

    train = json.load(open(args.split))["train"]
    rng = np.random.default_rng(0)
    picks = rng.choice(len(train), size=min(args.calibration_images, len(train)), replace=False)
    export_int8(fp32, int8, [os.path.join(args.images_dir, train[i]) for i in sorted(picks)])
    for p in (fp32, int8):
        print(f"{p}: {os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
