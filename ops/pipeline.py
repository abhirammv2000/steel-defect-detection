"""The whole path from data to a served model, as one command.

    validate -> split -> train -> evaluate -> export -> evaluate int8 -> bench
             -> drift reference -> register -> gate and promote -> track

Each stage is a separate process (`python -m ...`), so a failure stops the run
at that stage with its own exit code, and training's memory is released before
the CPU stages start. Every run is logged to MLflow with its parameters,
per-epoch curves, evaluations, the dataset fingerprint and the int8 model.

    python -m ops.pipeline                       # everything, trains here
    python -m ops.pipeline --skip train          # weights came from the GPU box
    python -m ops.pipeline --only track          # log an existing run again

MLflow writes to ./mlflow.db by default; `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
"""
import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable
M = "models"

STAGES = [
    ("validate", [PY, "-m", "ops.validate_data", "--out", f"{M}/data_report.json"]),
    ("split", [PY, "-m", "training.split"]),
    ("train", [PY, "-m", "training.train"]),
    ("evaluate", [PY, "-m", "training.evaluate", "--backend", "torch", "--model", f"{M}/steel_defect_unet.pt",
                  "--out", f"{M}/eval_torch.json"]),
    ("export", [PY, "-m", "ops.export"]),
    ("evaluate_fp32", [PY, "-m", "training.evaluate", "--backend", "onnx", "--model", f"{M}/export/unet_fp32.onnx",
                       "--out", f"{M}/eval_fp32.json"]),
    ("evaluate_int8", [PY, "-m", "training.evaluate", "--backend", "onnx", "--model", f"{M}/export/unet_int8.onnx",
                       "--out", f"{M}/eval_int8.json"]),
    ("bench", [PY, "-m", "ops.bench", f"{M}/export/unet_fp32.onnx", f"{M}/export/unet_int8.onnx"]),
    ("drift_reference", [PY, "-m", "ops.drift", "reference"]),
]


def register_and_promote(log) -> dict:
    from ops import registry
    version = registry.add(f"{M}/export/unet_int8.onnx", f"{M}/eval_int8.json", note="pipeline")
    before = registry.current()
    try:
        registry.promote(version)
        outcome = {"version": version, "promoted": True, "previous": before}
    except registry.GateRefused as refused:
        outcome = {"version": version, "promoted": False, "current": before, "reason": str(refused)}
    log(f"register: {outcome}")
    return outcome


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def track(outcome: dict | None) -> str:
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("steel-defect-segmentation")
    run = _load(f"{M}/training_run.json") or {}
    data = _load(f"{M}/data_report.json") or {}
    with mlflow.start_run() as active:
        mlflow.log_params({k: run[k] for k in ("epochs", "batch_size", "lr", "encoder", "device", "best_epoch",
                                               "train_images", "val_images") if k in run})
        mlflow.log_param("resize", "x".join(map(str, run.get("resize", []))))
        mlflow.set_tags({"data_fingerprint": data.get("fingerprint", "unknown"),
                         "data_images": data.get("images", "unknown")})
        for h in run.get("history", []):
            mlflow.log_metrics({k: v for k, v in h.items() if isinstance(v, (int, float)) and k != "epoch"},
                               step=h["epoch"])
        for name in ("torch", "fp32", "int8"):
            ev = _load(f"{M}/eval_{name}.json")
            if ev:
                mlflow.log_metrics({f"test_{name}_kaggle_dice": ev["test"]["kaggle_dice"],
                                    f"test_{name}_defect_dice": ev["test"]["defect_dice"],
                                    f"test_{name}_recall": ev["test"]["defect_present"]["recall"],
                                    f"test_{name}_precision": ev["test"]["defect_present"]["precision"]})
        bench = _load(f"{M}/bench.json")
        for r in (bench or {}).get("results", []):
            mlflow.log_metric(f"cpu_p50_ms_{r['model'].removesuffix('.onnx')}", r["p50_ms"])
        if outcome:
            mlflow.set_tags({"registry_version": outcome["version"], "promoted": outcome["promoted"]})
        for path in ("training_run.json", "data_report.json", "eval_torch.json", "eval_fp32.json",
                     "eval_int8.json", "bench.json", "drift_reference.json", "split.json"):
            if os.path.exists(f"{M}/{path}"):
                mlflow.log_artifact(f"{M}/{path}", "records")
        if os.path.exists(f"{M}/export/unet_int8.onnx"):
            mlflow.log_artifact(f"{M}/export/unet_int8.onnx", "model")
        return active.info.run_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", nargs="*", default=[], help="stage names to skip")
    parser.add_argument("--only", nargs="*", default=None, help="run just these stages")
    args = parser.parse_args()
    names = [n for n, _ in STAGES] + ["register", "track"]
    wanted = [n for n in names if (args.only is None or n in args.only) and n not in args.skip]

    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": []}

    def log(msg):
        print(f"[pipeline] {msg}", flush=True)

    outcome = None
    for name, cmd in STAGES:
        if name not in wanted:
            continue
        log(f"{name}: {' '.join(cmd[1:])}")
        t0 = time.time()
        code = subprocess.call(cmd)
        record["stages"].append({"stage": name, "exit": code, "seconds": round(time.time() - t0, 1)})
        if code != 0:
            log(f"{name} failed with exit code {code}, stopping")
            json.dump(record, open(f"{M}/pipeline_run.json", "w"), indent=2)
            raise SystemExit(code)
    if "register" in wanted:
        outcome = register_and_promote(log)
        record["register"] = outcome
    if "track" in wanted:
        record["mlflow_run_id"] = track(outcome)
        log(f"tracked in MLflow run {record['mlflow_run_id']}")
    json.dump(record, open(f"{M}/pipeline_run.json", "w"), indent=2)


if __name__ == "__main__":
    main()
