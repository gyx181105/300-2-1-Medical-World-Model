import torch
import pytest

from packages.training.benchmark_provenance import dataset_sha256, observation_sha256, json_sha256


def test_dataset_hash_changes_with_patient_content(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    patient = tmp_path / "patient.json"
    patient.write_text('{"afp": 10}')
    before = dataset_sha256(tmp_path)
    assert before == dataset_sha256(tmp_path)
    patient.write_text('{"afp": 11}')
    assert before != dataset_sha256(tmp_path)


def test_missing_manifest(tmp_path):
    with pytest.raises(ValueError):
        dataset_sha256(tmp_path)


def test_observation_hash_excludes_dynamics():
    state = {"observation.weight": torch.tensor([1., 2.]), "dynamics.weight": torch.tensor([3.])}
    before = observation_sha256(state)
    state["dynamics.weight"] += 1
    assert before == observation_sha256(state)
    state["observation.weight"] += 1
    assert before != observation_sha256(state)


def test_json_hash_key_order():
    assert json_sha256({"a": 1, "b": 2}) == json_sha256({"b": 2, "a": 1})
