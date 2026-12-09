"""V0.3 minimal training-to-inference acceptance gate for compiled MSP datasets."""
import argparse
import json
from pathlib import Path

import torch

from packages.data.dataset import FeatureNormalizer, collate_trajectories
from packages.data.dataset_compiler import read_payload
from packages.training.benchmark_provenance import file_sha256, json_sha256
from packages.world_model.checkpoint_io import load_mwm_d_best


@torch.no_grad()
def verify(checkpoint, dataset):
    model, ck = load_mwm_d_best(checkpoint)
    config = ck["config"]
    digest = file_sha256(dataset)
    if config["training_dataset_sha256"] != digest:
        raise ValueError("Dataset fingerprint mismatch")
    payload = read_payload(dataset)
    if config["training_splits_sha256"] != json_sha256(payload["split_ids"]):
        raise ValueError("Split fingerprint mismatch")
    for key in ("mean", "std"):
        if not torch.equal(ck["normalizer"][key], payload["normalizer"][key]):
            raise ValueError("Normalizer mismatch")
    if ck["normalizer"]["log_afp"] != payload["normalizer"]["log_afp"]:
        raise ValueError("AFP normalization mismatch")
    item = next((x for x in payload["datasets"]["val"]["items"]
                 if x["length"] >= 2), None)
    if item is None:
        raise ValueError("No validation trajectory with two visits")
    batch = collate_trajectories([item])
    normalizer = FeatureNormalizer.from_state_dict(ck["normalizer"])
    batch["features"] = normalizer.transform(batch["features"]).masked_fill(
        batch["missing"].bool(), 0)
    horizon = min(5, batch["features"].shape[1] - 1)
    # Encode only the first visit. Future actions and intervals are replay
    # conditions; no future clinical measurements enter the encoder.
    prefix = {k: v[:, :1] if isinstance(v, torch.Tensor) and v.ndim >= 2 else v
              for k, v in batch.items()}
    prefix["lengths"] = torch.ones_like(batch["lengths"])
    state = model.encode_states(prefix)[:, 0]
    latent = model.rollout(state, batch["treatment"][:, :horizon],
                           batch["delta_t"][:, 1:horizon+1])
    prediction = model.observation.reconstructor(latent)
    if not torch.isfinite(prediction).all() or not torch.isfinite(latent).all():
        raise ValueError("Non-finite rollout")
    return {"status": "passed", "research_only": True,
            "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": file_sha256(checkpoint),
            "dataset_sha256": digest, "split": "val",
            "horizon_visits": horizon, "prediction_shape": list(prediction.shape),
            "prediction_normalized": prediction[0].tolist(),
            "protocol": "first-visit conditional replay; finite-output smoke only"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.checkpoint, args.data)
    body = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
