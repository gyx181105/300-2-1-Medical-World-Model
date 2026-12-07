"""B-05A: paired observation missingness stress test, research only."""
import hashlib
import torch
from packages.training.uncertainty_metrics import summarize_predictions
from packages.training.prediction_metrics import last_observed_values

def corrupt_batch(batch, rate, seed=42):
    """Nested patient-specific masks; never mutate labels, padding or actions."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0,1]")
    eligible = ~batch["missing"].bool() & batch["pad_mask"].bool().unsqueeze(-1)
    draws = []
    for pid in batch["patient_ids"]:
        digest = hashlib.sha256(f"{seed}:{pid}".encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
        draws.append(torch.rand(batch["features"].shape[1:], generator=generator))
    removed = eligible & (torch.stack(draws).to(eligible.device) < rate)
    result = dict(batch)
    result["missing"] = batch["missing"].bool() | removed
    result["features"] = batch["features"].masked_fill(removed, 0)
    return result, int(removed.sum()), int(eligible.sum())

@torch.no_grad()
def evaluate_missingness(model, loader, device, rates=(0,.1,.2,.3,.5,.7), seed=42):
    """Score every scenario against the original observed targets, not masked targets.
    The current causal GRU and causal residual anchor permit whole-sequence masking.
    Future treatment schedules and visit intervals remain known as in B-04.
    """
    if not rates or rates[0] != 0 or sorted(set(rates)) != list(rates):
        raise ValueError("rates must be unique ascending and start at zero")
    model.eval()
    rows = []
    for rate in rates:
        buckets = {}
        removed = eligible = 0
        baseline_sse = 0.0
        baseline_count = 0
        for original in loader:
            original = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in original.items()}
            batch, n, d = corrupt_batch(original, rate, seed)
            removed += n
            eligible += d
            states = model.world_model.dynamics.encode_states(batch)
            persistence = last_observed_values(batch)
            for h in range(1,min(model.max_horizon,states.shape[1]-1)+1):
                out = model.predict_windows(batch, states, h)
                target = original["features"][:,h:]
                observed = (~original["missing"][:,h:].bool()
                            & original["pad_mask"][:,h:].bool().unsqueeze(-1)
                            & original["pad_mask"][:,:-h].bool().unsqueeze(-1))
                if not observed.any():
                    continue
                values = dict(mean=out["mean"],variance=out["variance"],target=target,observed=observed)
                bucket = buckets.setdefault(h,{k:[] for k in values})
                for k,v in values.items():
                    bucket[k].append(v.reshape(-1,v.shape[-1]).cpu())
                baseline_sse += (persistence[:,:-h][observed].double()-target[observed].double()).square().sum().item()
                baseline_count += int(observed.sum())
        predictions = {h:{k:torch.cat(v) for k,v in b.items()} for h,b in buckets.items()}
        if not predictions or not eligible:
            raise RuntimeError("empty evaluation")
        report = summarize_predictions(predictions)
        if rows:
            reference = rows[0]["metrics"]
            if [(r["horizon"],r["count"]) for r in report["rollout"]] != [(r["horizon"],r["count"]) for r in reference["rollout"]]:
                raise RuntimeError("target counts changed")
        rows.append({"rate":rate,"actual_added_missing_rate":removed/eligible,
                     "removed":removed,"eligible":eligible,"metrics":report,
                     "persistence_mse":baseline_sse/baseline_count})
    for row in rows:
        base = rows[0]["metrics"]["overall"]["mse"]
        row["mse_change"] = row["metrics"]["overall"]["mse"]-base
    return {"model":"MWM-B","task":"MWM-B-05A","version":"0.1.0","research_only":True,
            "seed":seed,"metric_space":"clinical_normalized","target_policy":"original_observed",
            "scenarios":rows}
