import pytest

from ops import registry
from ops.registry import GateRefused


def test_first_model_is_promoted_and_becomes_current(onnx_models, registry_dir, evals):
    v = registry.add(onnx_models[0], evals("a", 0.90, 0.90))
    assert len(v) == 12 and registry.verify(v)
    registry.promote(v)
    assert registry.current() == v
    assert registry.history() == [v]


def test_version_is_the_file_hash(onnx_models, registry_dir, evals):
    assert registry.add(onnx_models[0], evals("a", 0.9, 0.9)) == registry.sha256(onnx_models[0])[:12]


def test_a_worse_candidate_is_refused_and_current_does_not_move(onnx_models, registry_dir, evals):
    v0 = registry.add(onnx_models[0], evals("a", 0.90, 0.90))
    registry.promote(v0)
    v1 = registry.add(onnx_models[1], evals("b", 0.88, 0.90))
    with pytest.raises(GateRefused, match="Kaggle Dice"):
        registry.promote(v1)
    assert registry.current() == v0


def test_lower_recall_alone_is_refused(onnx_models, registry_dir, evals):
    registry.promote(registry.add(onnx_models[0], evals("a", 0.90, 0.90)))
    v1 = registry.add(onnx_models[1], evals("b", 0.95, 0.80))
    with pytest.raises(GateRefused, match="recall"):
        registry.promote(v1)


def test_inside_the_tolerance_is_promoted(onnx_models, registry_dir, evals):
    registry.promote(registry.add(onnx_models[0], evals("a", 0.900, 0.900)))
    v1 = registry.add(onnx_models[1], evals("b", 0.897, 0.898))
    registry.promote(v1)
    assert registry.current() == v1


def test_rollback_goes_back_one_and_twice_is_refused(onnx_models, registry_dir, evals):
    v0 = registry.add(onnx_models[0], evals("a", 0.90, 0.90))
    registry.promote(v0)
    v1 = registry.add(onnx_models[1], evals("b", 0.91, 0.91))
    registry.promote(v1)
    assert registry.rollback() == v0
    assert registry.current() == v0
    with pytest.raises(GateRefused, match="nothing to roll back"):
        registry.rollback()


def test_a_changed_file_fails_verification_and_cannot_be_promoted(onnx_models, registry_dir, evals, tmp_path):
    v = registry.add(onnx_models[0], evals("a", 0.9, 0.9))
    model = tmp_path / "registry" / v / "model.onnx"
    data = bytearray(model.read_bytes())
    data[-10] ^= 0xFF
    model.write_bytes(bytes(data))
    assert not registry.verify(v)
    with pytest.raises(GateRefused, match="sha256"):
        registry.promote(v)


def test_force_skips_the_metric_gate_but_not_the_checksum(onnx_models, registry_dir, evals):
    registry.promote(registry.add(onnx_models[0], evals("a", 0.90, 0.90)))
    v1 = registry.add(onnx_models[1], evals("b", 0.50, 0.50))
    registry.promote(v1, force=True)
    assert registry.current() == v1
