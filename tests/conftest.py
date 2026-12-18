"""A tiny registry with real ONNX models, built once per test session.

The weights are random (no download, no trained file needed), so these tests
check the machinery, not accuracy: export, checksum, gate, rollback, serving.
"""
import json
import os

import pytest


def fake_eval(path, kaggle_dice, recall):
    result = {
        "threshold": 0.5, "min_area": [0, 0, 0, 0],
        "val": {"kaggle_dice": kaggle_dice},
        "test": {"kaggle_dice": kaggle_dice, "defect_dice": 0.5,
                 "defect_present": {"recall": recall, "precision": 0.9}},
    }
    with open(path, "w") as f:
        json.dump(result, f)
    return str(path)


@pytest.fixture(scope="session")
def onnx_models(tmp_path_factory):
    """Two different ONNX files from two random U-Nets."""
    import torch

    from app.predictor import build_unet
    from ops.export import export_fp32

    out = tmp_path_factory.mktemp("onnx")
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        weights = out / f"w{seed}.pt"
        torch.save(build_unet().state_dict(), weights)
        path = out / f"m{seed}.onnx"
        export_fp32(str(weights), str(path))
        paths.append(str(path))
    return paths


@pytest.fixture
def registry_dir(tmp_path, monkeypatch):
    from ops import registry
    path = tmp_path / "registry"
    path.mkdir()
    monkeypatch.setattr(registry, "REGISTRY", str(path))
    return str(path)


@pytest.fixture
def evals(tmp_path):
    def make(name, kaggle_dice, recall):
        return fake_eval(tmp_path / f"{name}.json", kaggle_dice, recall)
    return make


@pytest.fixture
def served(onnx_models, registry_dir, evals, tmp_path, monkeypatch):
    """The API serving model 0 from a fresh registry, with a drift reference."""
    from ops import registry
    from ops.drift import build_reference

    v0 = registry.add(onnx_models[0], evals("e0", 0.90, 0.90))
    registry.promote(v0)
    reference = build_reference([{"brightness": 80 + i % 20, "contrast": 40 + i % 10, "sharpness": 5 + (i % 7) / 10}
                                 for i in range(500)])
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(reference))

    import app.main as main
    monkeypatch.setattr(main, "DRIFT_REFERENCE", str(ref_path))
    main._state.clear()
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token")
    yield main, v0
    main._state.clear()
    os.environ.pop("ADMIN_TOKEN", None)
