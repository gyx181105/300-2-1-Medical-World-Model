from apps.back.routes.training_runs import experiment_fingerprints, PROJECT_ROOT


def test_training_variables_do_not_split_research_group():
    config = {"data": "artifacts/msp-v01", "observation_checkpoint": "artifacts/mwm-o-v01/best.pt",
              "epochs": 100, "lr": .001, "seed": 42, "algorithm": {"type": "residual"}}
    splits = {"test": ["p1"]}
    a = experiment_fingerprints(config, splits, config["algorithm"])
    b = experiment_fingerprints({**config, "epochs": 10}, splits, config["algorithm"])
    assert a["protocol_id"] == b["protocol_id"]
    assert a["control_id"] != b["control_id"]
    assert a["config_id"] != b["config_id"]
    c = experiment_fingerprints({**config, "algorithm": {"type": "mlp"}}, splits, {"type": "mlp"})
    assert a["protocol_id"] == c["protocol_id"]
    assert a["control_id"] == c["control_id"]
    assert a["config_id"] != c["config_id"]
    d = experiment_fingerprints(config, {"test": ["p2"]}, config["algorithm"])
    assert a["protocol_id"] != d["protocol_id"]
    e = experiment_fingerprints({**config, "data": str(PROJECT_ROOT / config["data"])}, splits, config["algorithm"])
    assert a["protocol_id"] == e["protocol_id"]
