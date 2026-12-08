"""Re-evaluate a completed MWM-D checkpoint without training or overwriting reports."""
import argparse
import json
from pathlib import Path

import torch

from packages.data.msp_dataset import create_msp_loaders
from packages.data.dataset import FeatureNormalizer
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.world_model.dynamics_model import DynamicsModel
from packages.training.dynamics_metrics import evaluate_dynamics
from scripts.train_observation import resolve_device
from packages.training.time_consistency import evaluate_time_consistency
from packages.training.benchmark_provenance import dataset_sha256, file_sha256, json_sha256, observation_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    data_hash = dataset_sha256(args.data)
    checkpoint_hash = file_sha256(args.run / "best.pt")
    best = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    config = best["config"]
    if config["model"] != "MWM-D" or config["feature_keys"] != list(CLINICAL_FEATURE_KEYS):
        raise ValueError("Incompatible checkpoint")
    if config.get("training_dataset_sha256") not in (None, data_hash):
        raise ValueError("Training dataset differs")
    bundle = create_msp_loaders(args.data, batch_size=config["batch_size"], seed=config["seed"])
    if bundle["split_ids"] != json.loads((args.run / "splits.json").read_text()):
        raise ValueError("Patient splits differ")
    saved = best["normalizer"]
    current = bundle["normalizer"].state_dict()
    if any(not torch.equal(saved[k], current[k]) for k in ("mean", "std")) or saved["log_afp"] != current["log_afp"]:
        raise ValueError("Normalization differs")
    model = DynamicsModel.from_checkpoint(
        config["observation_checkpoint"], hidden_dim=config["hidden_dim"],
        rollout_steps=config["rollout_steps"], dynamics_config=config["algorithm"])
    model.load_state_dict(best["model_state"], strict=True)
    device = resolve_device(args.device)
    model.to(device)
    result = evaluate_dynamics(model, bundle["loaders"][args.split], device,
                               FeatureNormalizer.from_state_dict(saved), max_horizon=5)
    result["time_consistency"] = evaluate_time_consistency(model, bundle["loaders"][args.split], device, days=(30, 90, 180), steps=3)
    if data_hash != dataset_sha256(args.data) or checkpoint_hash != file_sha256(args.run / "best.pt"):
        raise RuntimeError("Evaluation inputs changed during evaluation")
    protocol = {"dataset_sha256": data_hash, "observation_sha256": observation_sha256(best["model_state"]),
                "splits_sha256": json_sha256(bundle["split_ids"]),
                "normalizer_sha256": json_sha256({"mean": saved["mean"].tolist(), "std": saved["std"].tolist(), "log_afp": saved["log_afp"]}),
                "split": args.split, "max_horizon": 5, "feature_keys": config["feature_keys"],
                "treatment_alignment": config.get("treatment_alignment"), "metric_version": "clinical-persistence-temporal-v2", "temporal_days": [30, 90, 180], "temporal_substeps": 3}
    provenance = {**protocol, "protocol_id": json_sha256(protocol), "checkpoint_sha256": checkpoint_hash}
    report = {"model": "MWM-D", "research_only": True, "split": args.split,
              "run": args.run.name, "best_epoch": best["epoch"], "config": config,
              "dataset_content_verified": config.get("training_dataset_sha256") == data_hash, "provenance": provenance, "metrics": result}
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print("Benchmark written:", args.out)


if __name__ == "__main__":
    main()
