"""Send real test images to a running service and report throughput and latency.

    python -m ops.loadtest --url http://127.0.0.1:8020 --concurrency 4 --requests 200
"""
import argparse
import json
import os
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _post(url: str, name: str, data: bytes) -> tuple[float, int]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(f"{url}/predict", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    return (time.perf_counter() - t0) * 1000, status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8020")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--split", default="models/split.json")
    parser.add_argument("--images-dir", default="severstal-steel-defect-detection/train_images")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    # 200 distinct images, the drift window's size, so a load test also looks like normal traffic to the drift check
    names = json.load(open(args.split))["test"][:200]
    images = [(n, open(os.path.join(args.images_dir, n), "rb").read()) for n in names]
    jobs = [images[i % len(images)] for i in range(args.requests)]

    started = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda job: _post(args.url, *job), jobs))
    seconds = time.perf_counter() - started

    ms = np.array([r[0] for r in results])
    errors = sum(1 for r in results if r[1] != 200)
    report = {"concurrency": args.concurrency, "requests": args.requests, "errors": errors,
              "rps": round(args.requests / seconds, 2), "p50_ms": round(float(np.percentile(ms, 50)), 1),
              "p95_ms": round(float(np.percentile(ms, 95)), 1), "max_ms": round(float(ms.max()), 1)}
    print(json.dumps(report))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
