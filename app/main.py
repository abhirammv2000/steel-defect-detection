"""Inference service for the steel defect segmentation model.

It serves whatever version the registry marks CURRENT (ops/registry.py), after
checking the file's sha256 against its manifest. A mismatch stops startup, so a
damaged or swapped model never serves. Threshold and minimum areas come from the
manifest, the values that were measured on validation for that exact file.

Endpoints:
  POST /predict          segmentation summary, defect_present, grade, model_version
  GET  /health           status and the model version being served
  GET  /drift            input drift over the last images (ops/drift.py)
  GET  /metrics          Prometheus
  POST /admin/reload     load CURRENT again after a promote or rollback;
                         needs ADMIN_TOKEN, and is off when it is not set
  GET  /                 demo page when DEMO_DIR is set (app/demo.py), else the API docs
"""
import hmac
import json
import os
import threading
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.demo import make_router
from app.grading import compute_grade
from app.image import NUM_CLASSES, preprocess
from app.postprocess import masks_from_probs
from app.predictor import OnnxPredictor
from ops import registry
from ops.drift import ALERT, STATS, DriftMonitor, image_stats

DRIFT_REFERENCE = os.environ.get("DRIFT_REFERENCE", "models/drift_reference.json")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

PREDICTIONS = Counter("steel_predictions_total", "Predictions served", ["model_version", "defect_present"])
LATENCY = Histogram("steel_predict_seconds", "Time inside /predict",
                    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5))
MODEL_INFO = Gauge("steel_model_info", "1 for the model version being served", ["model_version"])
DRIFT_PSI = Gauge("steel_input_drift_psi", "PSI of the recent images against the training images", ["stat"])
DRIFT_ALERT = Gauge("steel_input_drift_alert", "1 when any statistic's PSI is above the alert level")
DEFECT_RATE = Gauge("steel_recent_defect_rate", "Share of recent images called defective")

_lock = threading.Lock()
_state: dict = {}


def load_current() -> dict:
    version = registry.current()
    if version is None:
        raise RuntimeError(f"no CURRENT model in {registry.REGISTRY}")
    if not registry.verify(version):
        raise RuntimeError(f"model {version} does not match its manifest sha256, refusing to serve it")
    manifest = registry.manifest(version)
    predictor = OnnxPredictor(os.path.join(registry.REGISTRY, version, "model.onnx"))
    return {"version": version, "manifest": manifest, "predictor": predictor}


def state() -> dict:
    with _lock:
        if not _state:
            _state.update(load_current())
            MODEL_INFO.labels(_state["version"]).set(1)
            reference = json.load(open(DRIFT_REFERENCE)) if os.path.exists(DRIFT_REFERENCE) else None
            _state["drift"] = DriftMonitor(reference) if reference else None
        return _state


@asynccontextmanager
async def lifespan(_app):
    state()  # load and verify the model before taking requests
    yield


app = FastAPI(title="Steel Defect Detection", lifespan=lifespan)
app.include_router(make_router(lambda: state()))


@app.get("/health")
def health():
    return {"status": "healthy", "model_version": state()["version"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 5 MB")
    # Inference takes hundreds of milliseconds of CPU. Run on the event loop, it
    # held /health and /metrics for 1 to 3 s under load, so it runs in a thread.
    return await run_in_threadpool(_infer, raw)


def _infer(raw: bytes) -> dict:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    started = time.perf_counter()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    s = state()
    manifest = s["manifest"]
    probs = s["predictor"].predict(preprocess(image)[None])[0]
    masks = masks_from_probs(probs, manifest["threshold"], manifest["min_area"])
    total_pixels = masks.shape[1] * masks.shape[2]

    per_class = [{
        "class_id": c + 1,
        "defect_present": bool(masks[c].any()),
        "area_fraction": round(float(masks[c].sum()) / total_pixels, 5),
        "max_confidence": round(float(probs[c].max()), 4),
    } for c in range(NUM_CLASSES)]
    defect_present = any(c["defect_present"] for c in per_class)

    if s["drift"] is not None:
        with _lock:
            s["drift"].add(image_stats(image), defect_present)
            report = s["drift"].report()
        if report:
            for name in STATS:
                DRIFT_PSI.labels(name).set(report[name]["psi"])
            DRIFT_ALERT.set(1 if report["drift"] else 0)
            DEFECT_RATE.set(report["defect_rate"])

    PREDICTIONS.labels(s["version"], str(defect_present).lower()).inc()
    LATENCY.observe(time.perf_counter() - started)
    return {
        "model_version": s["version"],
        "defect_present": defect_present,
        "classes": per_class,
        "grade": compute_grade(per_class),
    }


@app.get("/drift")
def drift():
    monitor = state()["drift"]
    if monitor is None:
        return {"status": "no reference loaded"}
    with _lock:
        report = monitor.report()
    if report is None:
        return {"status": f"need {monitor.min_images} images, have {len(monitor.window)}", "alert_psi": ALERT}
    return report | {"alert_psi": ALERT}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/admin/reload")
def reload(x_admin_token: str = Header(default="")):
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token or not hmac.compare_digest(token, x_admin_token):
        raise HTTPException(status_code=403, detail="Forbidden")
    try:
        fresh = load_current()
    except RuntimeError as error:
        # keep serving the model that is already loaded
        raise HTTPException(status_code=409, detail=str(error))
    with _lock:
        old = _state.get("version")
        _state.update(fresh)
    if old:
        MODEL_INFO.labels(old).set(0)
    MODEL_INFO.labels(fresh["version"]).set(1)
    return {"model_version": fresh["version"], "previous": old}
