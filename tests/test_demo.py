"""The demo page and its endpoints, on a random-weight model and a made-up sample."""
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient


def _demo_dir(tmp_path):
    (tmp_path / "demo" / "samples").mkdir(parents=True)
    img = np.random.default_rng(0).integers(0, 255, (256, 1600, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "demo" / "samples" / "a.jpg"), img)
    samples = [{"name": "a.jpg", "kind": "class 3", "labels": [[3, "1 500 3000 200"]]}]
    (tmp_path / "demo" / "samples.json").write_text(json.dumps(samples))
    return str(tmp_path / "demo")


def test_without_demo_dir_home_goes_to_the_api_docs(served, monkeypatch):
    main, _ = served
    monkeypatch.delenv("DEMO_DIR", raising=False)
    with TestClient(main.app) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
        assert client.get("/demo/samples").status_code == 404


def test_a_sample_returns_label_and_prediction(served, tmp_path, monkeypatch):
    main, v0 = served
    monkeypatch.setenv("DEMO_DIR", _demo_dir(tmp_path))
    with TestClient(main.app) as client:
        assert "Steel defect detection" in client.get("/").text
        assert client.get("/demo/samples").json() == [{"name": "a.jpg", "kind": "class 3"}]
        assert client.get("/demo/samples/a.jpg").headers["content-type"] == "image/jpeg"
        body = client.get("/demo/predict/a.jpg?blur=true").json()
    assert body["model_version"] == v0 and body["blur"] is True
    assert [c["labelled"] for c in body["classes"]] == [False, False, True, False]
    assert set(body["images"]) == {"input", "label", "prediction"}
    assert body["images"]["prediction"].startswith("data:image/jpeg;base64,")


def test_only_listed_samples_can_be_read(served, tmp_path, monkeypatch):
    main, _ = served
    monkeypatch.setenv("DEMO_DIR", _demo_dir(tmp_path))
    with TestClient(main.app) as client:
        assert client.get("/demo/predict/b.jpg").status_code == 404
        assert client.get("/demo/samples/..%2Fsamples.json").status_code == 404


def test_upload_has_no_label_and_demo_traffic_skips_the_drift_window(served, tmp_path, monkeypatch):
    main, _ = served
    monkeypatch.setenv("DEMO_DIR", _demo_dir(tmp_path))
    jpeg = cv2.imencode(".jpg", np.full((256, 1600, 3), 120, np.uint8))[1].tobytes()
    with TestClient(main.app) as client:
        before = len(main.state()["drift"].window)
        body = client.post("/demo/upload", files={"file": ("x.jpg", jpeg, "image/jpeg")}, data={"blur": "false"}).json()
        assert len(main.state()["drift"].window) == before
        assert client.post("/demo/upload", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert "label" not in body["images"] and body["classes"][0]["labelled"] is None
