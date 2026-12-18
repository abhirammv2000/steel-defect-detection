"""Single-image CPU latency of each model file, the way an edge box would run it.

Batch size 1, a fixed number of threads, a warm-up, then percentiles over real
test images (preprocessing not included, it is the same for every model).

    python -m ops.bench models/export/unet_fp32.onnx models/export/unet_int8.onnx --threads 4
"""
import argparse
import json
import os
import platform
import time

import numpy as np

from app.image import preprocess, read_rgb
from app.predictor import OnnxPredictor


def bench(path: str, images, threads: int, warmup: int = 5) -> dict:
    predictor = OnnxPredictor(path, threads=threads)
    for x in images[:warmup]:
        predictor.predict(x)
    times = []
    for x in images:
        t0 = time.perf_counter()
        predictor.predict(x)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"model": os.path.basename(path), "mb": round(os.path.getsize(path) / 1e6, 1), "threads": threads,
            "runs": len(t), "p50_ms": round(float(np.percentile(t, 50)), 1),
            "p95_ms": round(float(np.percentile(t, 95)), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--split", default="models/split.json")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--out", default="models/bench.json")
    args = parser.parse_args()

    test = json.load(open(args.split))["test"][:args.n]
    images = [preprocess(read_rgb(os.path.join(args.images_dir, n)))[None] for n in test]
    rows = [bench(m, images, args.threads) for m in args.models]
    result = {"cpu": platform.processor(), "cores": os.cpu_count(), "results": rows}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    for r in rows:
        print(f"{r['model']:<18} {r['mb']:>6} MB  p50 {r['p50_ms']} ms  p95 {r['p95_ms']} ms  ({r['threads']} threads)")


if __name__ == "__main__":
    main()
