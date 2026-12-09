"""Evaluate MWM-O with a shared fixed masking protocol."""
import argparse
import json
from pathlib import Path

import torch

from packages.data.msp_dataset import create_msp_loaders
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.world_model.checkpoint_io import attach_temporal_normalizer
from packages.world_model.observation import ObservationModel
from packages.training.benchmark_provenance import dataset_sha256, file_sha256, json_sha256
from scripts.train_observation import evaluate, resolve_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = p.parse_args()
    if args.out.exists():
        p.error("Output already exists")
    data_hash = dataset_sha256(args.data)
    path = args.run / "best.pt"
    checkpoint_hash = file_sha256(path)
    best = torch.load(path, map_location="cpu", weights_only=True)
    c = best["config"]
    if c["model"] != "MWM-O" or c["feature_keys"] != list(CLINICAL_FEATURE_KEYS) or c.get("treatment_alignment") != "previous_visit":
        raise ValueError("Incompatible observation checkpoint")
    if c.get("training_dataset_sha256") not in (None, data_hash):
        raise ValueError("Training dataset differs")
    bundle = create_msp_loaders(args.data, batch_size=32, seed=c["seed"])
    if bundle["split_ids"] != json.loads((args.run / "splits.json").read_text()):
        raise ValueError("Patient splits differ")
    saved = best["normalizer"]
    current = bundle["normalizer"].state_dict()
    if any(not torch.equal(saved[k], current[k]) for k in ("mean", "std")) or saved["log_afp"] != current["log_afp"]:
        raise ValueError("Normalization differs")
    device = resolve_device(args.device)
    model = ObservationModel(hidden_dim=c["hidden_dim"], latent_dim=c["latent_dim"],
                             encoder_config=c["encoder_config"], decoder_config=c["decoder_config"])
    # Temporal-enabled MWM-O stores a fitted TemporalFeatureNormalizer outside
    # model_state; attach it before evaluate() or build_temporal_input fails.
    attach_temporal_normalizer(model, best, config=c)
    model.load_state_dict(best["model_state"], strict=True)
    model.to(device)
    seed = 2026 if args.split == "val" else 2027
    protocol = {"dataset_sha256": data_hash, "splits_sha256": json_sha256(bundle["split_ids"]),
                "normalizer_sha256": json_sha256({"mean": saved["mean"].tolist(), "std": saved["std"].tolist(), "log_afp": saved["log_afp"]}),
                "split": args.split, "mask_seed": seed, "batch_size": 32,
                "mask_ratios": [0.1, 0.2, 0.4], "metric_version": "masked-reconstruction-v1",
                "feature_keys": c["feature_keys"], "treatment_alignment": c["treatment_alignment"]}
    metrics = {str(r): evaluate(model, bundle["loaders"][args.split], device, bundle["normalizer"], mask_ratio=r, seed=seed)
               for r in protocol["mask_ratios"]}
    if data_hash != dataset_sha256(args.data) or checkpoint_hash != file_sha256(path):
        raise RuntimeError("Inputs changed during evaluation")
    report = {"model": "MWM-O", "research_only": True, "run": args.run_id or args.run.name,
              "split": args.split, "config": c, "best_epoch": best["epoch"],
              "dataset_content_verified": c.get("training_dataset_sha256") == data_hash,
              "provenance": {**protocol, "protocol_id": json_sha256(protocol), "checkpoint_sha256": checkpoint_hash},
              "metrics": metrics}
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print("Benchmark written:", args.out)


if __name__ == "__main__":
    main()
