"""Keeps a device's model in step with the central registry, safely.

Runs on the edge box (cron or a systemd timer). Each pass:

  1. Read CURRENT from the registry (a folder or any static HTTP server, e.g. a
     bucket). Same as the active version: nothing to do.
  2. Download the manifest and model into a staging folder. Check the model's
     sha256 against the manifest, and that the version name is that hash.
  3. Smoke test the staged model on sample images kept on the device: it must
     load, return finite probabilities of the right shape, and stay under the
     latency budget on this hardware.
  4. Swap the active pointer atomically (write then rename), keeping the
     previous version on disk.
  5. Health check the running service (reload it, confirm it reports the new
     version). If that fails, point back to the previous version and reload again.

Every step is appended to events.jsonl on the device, so what each box ran and
when can be audited. A bad download, a model that fails on this hardware, or a
service that will not come up never leaves the device without a working model.

    python -m ops.edge_agent --registry https://models.example/registry --device-dir /opt/steel \
        --samples /opt/steel/samples --reload-url http://127.0.0.1:8020/admin/reload
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request

import numpy as np

KEEP_VERSIONS = 2


class UpdateRejected(Exception):
    pass


def _fetch(registry: str, path: str) -> bytes:
    if registry.startswith(("http://", "https://")):
        with urllib.request.urlopen(f"{registry.rstrip('/')}/{path}", timeout=30) as response:
            return response.read()
    with open(os.path.join(registry, path), "rb") as f:
        return f.read()


class EdgeAgent:
    def __init__(self, registry: str, device_dir: str, samples: list[np.ndarray],
                 latency_budget_ms: float = 1500, health_check=None):
        self.registry = registry
        self.device_dir = device_dir
        self.samples = samples
        self.latency_budget_ms = latency_budget_ms
        self.health_check = health_check  # callable(version) -> bool, or None
        os.makedirs(os.path.join(device_dir, "versions"), exist_ok=True)

    # pointers -----------------------------------------------------------------
    def _pointer(self, name):
        path = os.path.join(self.device_dir, name)
        return open(path).read().strip() if os.path.exists(path) else None

    def _set_pointer(self, name, version):
        tmp = os.path.join(self.device_dir, f"{name}.tmp")
        with open(tmp, "w") as f:
            f.write(version + "\n")
        os.replace(tmp, os.path.join(self.device_dir, name))

    def active(self):
        return self._pointer("ACTIVE")

    def model_path(self, version=None):
        return os.path.join(self.device_dir, "versions", version or self.active(), "model.onnx")

    def _event(self, **fields):
        with open(os.path.join(self.device_dir, "events.jsonl"), "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} | fields) + "\n")

    # steps --------------------------------------------------------------------
    def _stage(self, version) -> str:
        try:
            manifest = json.loads(_fetch(self.registry, f"{version}/manifest.json"))
            model = _fetch(self.registry, f"{version}/model.onnx")
            expected = manifest["sha256"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise UpdateRejected(f"could not download {version}: {error!r}")
        digest = hashlib.sha256(model).hexdigest()
        if digest != expected or not digest.startswith(version):
            raise UpdateRejected(f"checksum mismatch for {version}")
        staging = os.path.join(self.device_dir, "staging", version)
        os.makedirs(staging, exist_ok=True)
        with open(os.path.join(staging, "model.onnx"), "wb") as f:
            f.write(model)
        with open(os.path.join(staging, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        return staging

    def _smoke_test(self, staging) -> dict:
        from app.predictor import OnnxPredictor
        try:
            predictor = OnnxPredictor(os.path.join(staging, "model.onnx"))
        except Exception as error:  # onnxruntime raises several types for a bad graph
            raise UpdateRejected(f"model does not load: {error}")
        times = []
        for x in self.samples:
            t0 = time.perf_counter()
            probs = predictor.predict(x)
            times.append((time.perf_counter() - t0) * 1000)
            if probs.shape[:2] != (x.shape[0], 4) or probs.shape[2:] != x.shape[2:] or not np.isfinite(probs).all():
                raise UpdateRejected(f"bad output shape {probs.shape} or non-finite values")
        p95 = float(np.percentile(times, 95)) if times else 0.0
        if p95 > self.latency_budget_ms:
            raise UpdateRejected(f"p95 {p95:.0f} ms over the {self.latency_budget_ms:.0f} ms budget on this device")
        return {"p95_ms": round(p95, 1)}

    def _install(self, staging, version):
        target = os.path.join(self.device_dir, "versions", version)
        if os.path.exists(target):
            shutil.rmtree(target)
        os.replace(staging, target)

    def _prune(self):
        keep = {self.active(), self._pointer("PREVIOUS")}
        root = os.path.join(self.device_dir, "versions")
        old = sorted((v for v in os.listdir(root) if v not in keep),
                     key=lambda v: os.path.getmtime(os.path.join(root, v)))
        for v in old[:max(0, len(old) + len(keep - {None}) - KEEP_VERSIONS)]:
            shutil.rmtree(os.path.join(root, v))

    # one pass -----------------------------------------------------------------
    def sync(self) -> dict:
        current = self.active()
        try:
            wanted = _fetch(self.registry, "CURRENT").decode().strip()
        except OSError as error:  # URLError, HTTPError and a missing folder are all OSError
            # A flaky link is normal at the edge: keep serving and try on the next pass.
            self._event(action="registry_unreachable", active=current, reason=str(error))
            return {"action": "registry_unreachable", "active": current, "reason": str(error)}
        if wanted == current:
            return {"action": "none", "version": current}
        try:
            staging = self._stage(wanted)
            smoke = self._smoke_test(staging)
        except UpdateRejected as error:
            shutil.rmtree(os.path.join(self.device_dir, "staging", wanted), ignore_errors=True)
            self._event(action="rejected", version=wanted, active=current, reason=str(error))
            return {"action": "rejected", "version": wanted, "active": current, "reason": str(error)}

        self._install(staging, wanted)
        if current:
            self._set_pointer("PREVIOUS", current)
        self._set_pointer("ACTIVE", wanted)

        if self.health_check and not self.health_check(wanted):
            if current:
                self._set_pointer("ACTIVE", current)
                self.health_check(current)
            self._event(action="rolled_back", version=wanted, active=current, reason="health check failed")
            return {"action": "rolled_back", "version": wanted, "active": current}

        self._event(action="updated", version=wanted, previous=current, **smoke)
        self._prune()
        return {"action": "updated", "version": wanted, "previous": current, **smoke}


def http_health_check(reload_url: str, token: str):
    def check(version: str) -> bool:
        request = urllib.request.Request(reload_url, method="POST", headers={"x-admin-token": token})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read()).get("model_version") == version
        except OSError:
            return False
    return check


def main():
    from app.image import preprocess, read_rgb
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True, help="folder or http(s) base URL")
    parser.add_argument("--device-dir", required=True)
    parser.add_argument("--samples", required=True, help="folder of sample images kept on the device")
    parser.add_argument("--latency-budget-ms", type=float, default=1500)
    parser.add_argument("--reload-url", default=None)
    args = parser.parse_args()
    paths = sorted(os.path.join(args.samples, n) for n in os.listdir(args.samples) if n.endswith(".jpg"))[:10]
    samples = [preprocess(read_rgb(p))[None] for p in paths]
    check = http_health_check(args.reload_url, os.environ.get("ADMIN_TOKEN", "")) if args.reload_url else None
    result = EdgeAgent(args.registry, args.device_dir, samples, args.latency_budget_ms, check).sync()
    print(json.dumps(result))
    # non-zero for anything a timer's failure alerting should see
    raise SystemExit(0 if result["action"] in ("none", "updated") else 1)


if __name__ == "__main__":
    main()
