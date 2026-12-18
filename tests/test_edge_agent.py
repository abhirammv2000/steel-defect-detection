import json
import os

import numpy as np

from ops import registry
from ops.edge_agent import EdgeAgent

# a generous budget, so only the budget test depends on how fast this machine is
BUDGET = 60_000
SAMPLES = [np.random.default_rng(i).random((1, 3, 256, 1600), dtype=np.float32) for i in range(2)]


def _events(device):
    with open(os.path.join(device, "events.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_first_sync_installs_and_second_does_nothing(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=BUDGET)
    assert agent.sync()["action"] == "updated"
    assert agent.active() == v0 and os.path.exists(agent.model_path())
    assert agent.sync() == {"action": "none", "version": v0}


def test_update_keeps_the_previous_version_for_rollback(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=BUDGET)
    agent.sync()
    v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
    registry.promote(v1)
    result = agent.sync()
    assert result["action"] == "updated" and result["previous"] == v0
    assert agent.active() == v1
    assert os.path.exists(agent.model_path(v0))


def test_a_corrupted_download_is_rejected_and_the_old_model_stays(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=BUDGET)
    agent.sync()
    v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
    registry.promote(v1)
    path = os.path.join(registry_dir, v1, "model.onnx")
    data = bytearray(open(path, "rb").read())
    data[100] ^= 0xFF
    open(path, "wb").write(bytes(data))
    result = agent.sync()
    assert result["action"] == "rejected" and "checksum" in result["reason"]
    assert agent.active() == v0
    assert _events(str(tmp_path / "device"))[-1]["action"] == "rejected"


def test_a_model_too_slow_for_this_device_is_rejected(onnx_models, registry_dir, evals, tmp_path):
    registry.promote(registry.add(onnx_models[0], evals("a", 0.9, 0.9)))
    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=0.001)
    result = agent.sync()
    assert result["action"] == "rejected" and "budget" in result["reason"]
    assert agent.active() is None


def test_a_failed_health_check_rolls_back(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    calls = []

    def health(version):
        calls.append(version)
        return version == v0

    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=BUDGET, health_check=health)
    agent.sync()
    v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
    registry.promote(v1)
    result = agent.sync()
    assert result == {"action": "rolled_back", "version": v1, "active": v0}
    assert agent.active() == v0
    assert calls == [v0, v1, v0]


def test_an_unreachable_registry_keeps_the_model_and_logs_it(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    device = str(tmp_path / "device")
    EdgeAgent(registry_dir, device, SAMPLES, latency_budget_ms=BUDGET).sync()
    gone = EdgeAgent(str(tmp_path / "no-such-registry"), device, SAMPLES, latency_budget_ms=BUDGET)
    result = gone.sync()
    assert result["action"] == "registry_unreachable" and result["active"] == v0
    assert gone.active() == v0
    assert _events(device)[-1]["action"] == "registry_unreachable"


def test_a_version_missing_its_model_file_is_rejected(onnx_models, registry_dir, evals, tmp_path):
    v0 = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    registry.promote(v0)
    agent = EdgeAgent(registry_dir, str(tmp_path / "device"), SAMPLES, latency_budget_ms=BUDGET)
    agent.sync()
    v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.95))
    registry.promote(v1)
    os.remove(os.path.join(registry_dir, v1, "model.onnx"))
    result = agent.sync()
    assert result["action"] == "rejected" and "could not download" in result["reason"]
    assert agent.active() == v0
