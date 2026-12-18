"""The service end to end, on a small registry of random-weight ONNX models."""
import cv2
import numpy as np
from fastapi.testclient import TestClient

from ops import registry


def _jpeg(brightness=100, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(brightness, 20, size=(256, 1600, 3)), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_health_reports_the_served_version(served):
    main, v0 = served
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "healthy", "model_version": v0}


def test_predict_returns_the_contract(served):
    main, v0 = served
    with TestClient(main.app) as client:
        body = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).json()
    assert body["model_version"] == v0
    assert isinstance(body["defect_present"], bool)
    assert len(body["classes"]) == 4
    assert all(0 <= c["area_fraction"] <= 1 and 0 <= c["max_confidence"] <= 1 for c in body["classes"])
    assert body["grade"]["letter"] in ("A", "B", "C", "D")


def test_bad_and_oversized_uploads_are_refused(served):
    main, _ = served
    with TestClient(main.app) as client:
        assert client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
        big = b"0" * (5 * 1024 * 1024 + 1)
        assert client.post("/predict", files={"file": ("x.jpg", big, "image/jpeg")}).status_code == 413


def test_metrics_count_predictions_by_version(served):
    main, v0 = served
    with TestClient(main.app) as client:
        client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
        text = client.get("/metrics").text
    assert 'steel_predictions_total{defect_present=' in text and f'model_version="{v0}"' in text
    assert f'steel_model_info{{model_version="{v0}"}} 1.0' in text


def test_drift_alerts_when_the_camera_goes_dark(served, monkeypatch):
    main, _ = served
    with TestClient(main.app) as client:
        main.state()["drift"].min_images = 5
        for i in range(6):
            client.post("/predict", files={"file": ("a.jpg", _jpeg(brightness=20, seed=i), "image/jpeg")})
        report = client.get("/drift").json()
        assert report["drift"] is True
        assert "steel_input_drift_alert 1.0" in client.get("/metrics").text


def test_reload_needs_the_token_and_serves_the_new_current(served, onnx_models, evals):
    main, v0 = served
    with TestClient(main.app) as client:
        assert client.post("/admin/reload").status_code == 403
        assert client.post("/admin/reload", headers={"x-admin-token": "wrong"}).status_code == 403
        v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
        registry.promote(v1)
        r = client.post("/admin/reload", headers={"x-admin-token": "test-admin-token"})
        assert r.json() == {"model_version": v1, "previous": v0}
        assert client.get("/health").json()["model_version"] == v1
        registry.rollback()
        client.post("/admin/reload", headers={"x-admin-token": "test-admin-token"})
        assert client.get("/health").json()["model_version"] == v0


def test_reload_keeps_serving_when_the_new_file_is_damaged(served, onnx_models, evals, registry_dir):
    main, v0 = served
    with TestClient(main.app) as client:
        v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
        registry.promote(v1)
        path = f"{registry_dir}/{v1}/model.onnx"
        data = bytearray(open(path, "rb").read())
        data[-10] ^= 0xFF
        open(path, "wb").write(bytes(data))
        r = client.post("/admin/reload", headers={"x-admin-token": "test-admin-token"})
        assert r.status_code == 409
        assert client.get("/health").json()["model_version"] == v0


def test_the_service_refuses_to_start_on_a_damaged_model(served, registry_dir):
    import pytest
    main, v0 = served
    path = f"{registry_dir}/{v0}/model.onnx"
    data = bytearray(open(path, "rb").read())
    data[-10] ^= 0xFF
    open(path, "wb").write(bytes(data))
    main._state.clear()
    with pytest.raises(RuntimeError, match="sha256"):
        main.state()
