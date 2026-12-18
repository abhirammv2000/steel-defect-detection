"""A small file-based model registry: versioned models, a promotion gate, rollback.

    models/registry/
      CURRENT                  the version the service loads
      HISTORY                  every version that was CURRENT, oldest first
      <version>/model.onnx
      <version>/manifest.json  sha256, test metrics, post-processing, where it came from

A version is the first 12 hex characters of the model's sha256, so the same
file always gets the same name and two different files never share one.

The service checks the sha256 before it loads a model and refuses to start on a
mismatch, so a half-copied or swapped file never serves.

Promotion is gated on the fixed test split: a candidate replaces CURRENT only if
its test Kaggle Dice and its defect recall are each no more than TOLERANCE below
the current model's. Rollback moves CURRENT back to the previous entry in HISTORY.

    python -m ops.registry add --model models/export/unet_int8.onnx --eval models/eval_int8.json
    python -m ops.registry promote <version>
    python -m ops.registry rollback
    python -m ops.registry status
"""
import argparse
import hashlib
import json
import os
import shutil
import time

REGISTRY = os.environ.get("MODEL_REGISTRY", "models/registry")
TOLERANCE = 0.005


class GateRefused(Exception):
    pass


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return f.read().strip()


def current(registry: str | None = None) -> str | None:
    registry = registry or REGISTRY
    return _read(os.path.join(registry, "CURRENT")) or None


def history(registry: str | None = None) -> list[str]:
    registry = registry or REGISTRY
    text = _read(os.path.join(registry, "HISTORY"), "")
    return [line for line in text.splitlines() if line]


def manifest(version: str, registry: str | None = None) -> dict:
    registry = registry or REGISTRY
    with open(os.path.join(registry, version, "manifest.json")) as f:
        return json.load(f)


def _write_pointer(registry: str, version: str) -> None:
    # write then rename, so a reader never sees a half-written CURRENT
    tmp = os.path.join(registry, "CURRENT.tmp")
    with open(tmp, "w") as f:
        f.write(version + "\n")
    os.replace(tmp, os.path.join(registry, "CURRENT"))


def add(model_path: str, eval_path: str, registry: str | None = None, note: str = "") -> str:
    """Copy a model and its evaluation into the registry. Does not make it CURRENT."""
    registry = registry or REGISTRY
    with open(eval_path) as f:
        evaluation = json.load(f)
    digest = sha256(model_path)
    version = digest[:12]
    target = os.path.join(registry, version)
    os.makedirs(target, exist_ok=True)
    shutil.copyfile(model_path, os.path.join(target, "model.onnx"))
    record = {
        "version": version, "sha256": digest, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": os.path.basename(model_path), "note": note,
        "threshold": evaluation["threshold"], "min_area": evaluation["min_area"],
        "test": evaluation["test"], "val": evaluation["val"],
    }
    with open(os.path.join(target, "manifest.json"), "w") as f:
        json.dump(record, f, indent=2)
    return version


def verify(version: str, registry: str | None = None) -> bool:
    registry = registry or REGISTRY
    return sha256(os.path.join(registry, version, "model.onnx")) == manifest(version, registry)["sha256"]


def gate(candidate: dict, incumbent: dict | None, tolerance: float = TOLERANCE) -> list[str]:
    """Reasons to refuse, empty when the candidate may be promoted."""
    if incumbent is None:
        return []
    reasons = []
    for name, get in (("test Kaggle Dice", lambda m: m["test"]["kaggle_dice"]),
                      ("defect recall", lambda m: m["test"]["defect_present"]["recall"])):
        new, old = get(candidate), get(incumbent)
        if new < old - tolerance:
            reasons.append(f"{name} {new:.4f} is below the current {old:.4f} by more than {tolerance}")
    return reasons


def promote(version: str, registry: str | None = None, force: bool = False) -> None:
    registry = registry or REGISTRY
    if not verify(version, registry):
        raise GateRefused(f"{version}: model.onnx does not match its manifest sha256")
    incumbent = current(registry)
    reasons = gate(manifest(version, registry), manifest(incumbent, registry) if incumbent else None)
    if reasons and not force:
        raise GateRefused("; ".join(reasons))
    with open(os.path.join(registry, "HISTORY"), "a") as f:
        f.write(version + "\n")
    _write_pointer(registry, version)


def rollback(registry: str | None = None) -> str:
    """Make the version before CURRENT current again, and drop CURRENT from HISTORY."""
    registry = registry or REGISTRY
    past = history(registry)
    if len(past) < 2:
        raise GateRefused("nothing to roll back to")
    past.pop()
    previous = past[-1]
    if not verify(previous, registry):
        raise GateRefused(f"{previous}: model.onnx does not match its manifest sha256")
    with open(os.path.join(registry, "HISTORY"), "w") as f:
        f.write("".join(v + "\n" for v in past))
    _write_pointer(registry, previous)
    return previous


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--model", required=True)
    a.add_argument("--eval", required=True)
    a.add_argument("--note", default="")
    p = sub.add_parser("promote")
    p.add_argument("version")
    p.add_argument("--force", action="store_true", help="skip the metric gate (the checksum is still checked)")
    sub.add_parser("rollback")
    sub.add_parser("status")
    args = parser.parse_args()

    try:
        if args.cmd == "add":
            print(add(args.model, args.eval, note=args.note))
        elif args.cmd == "promote":
            promote(args.version, force=args.force)
            print(f"CURRENT is now {args.version}")
        elif args.cmd == "rollback":
            print(f"rolled back, CURRENT is now {rollback()}")
        else:
            cur = current()
            for v in sorted(os.listdir(REGISTRY)) if os.path.isdir(REGISTRY) else []:
                if os.path.isdir(os.path.join(REGISTRY, v)):
                    m = manifest(v)
                    mark = "*" if v == cur else " "
                    print(f"{mark} {v}  {m['source']:<18} test Kaggle Dice {m['test']['kaggle_dice']:.4f}  "
                          f"recall {m['test']['defect_present']['recall']:.3f}  {m['created']}")
    except GateRefused as error:
        raise SystemExit(f"refused: {error}")


if __name__ == "__main__":
    main()
