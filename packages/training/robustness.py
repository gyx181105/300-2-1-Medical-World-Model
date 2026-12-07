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
def evaluate_missingness(model, loader, device, rates=(0,.1,.2,.3,.5,.7), seed=42, *, features=False):
    """Score every scenario against the original observed targets, not masked targets.
    The current causal GRU and causal residual anchor permit whole-sequence masking.
    Future treatment schedules and visit intervals remain known as in B-04.
    """
    if not rates or rates[0] != 0 or sorted(set(rates)) != list(rates):
        raise ValueError("rates must be unique ascending and start at zero")
    from packages.data.schemas import CLINICAL_FEATURE_KEYS
    model.eval()
    rows = []
    scenarios = [None, *CLINICAL_FEATURE_KEYS] if features else rates
    for rate in scenarios:
        buckets = {}
        removed = eligible = 0
        baseline_sse = 0.0
        baseline_count = 0
        for original in loader:
            original = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in original.items()}
            batch, n, d = (mask_feature(original, rate) if features else corrupt_batch(original, rate, seed))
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
    result = {"model":"MWM-B","task":"MWM-B-05B" if features else "MWM-B-05A","version":"0.1.0","research_only":True,
            "seed":seed,"metric_space":"clinical_normalized","target_policy":"original_observed",
            "scenarios":rows}
    if features:
        result["feature_keys"] = list(CLINICAL_FEATURE_KEYS)
        reference = pooled_feature_mse(rows[0]["metrics"])
        for row in rows:
            row["masked_feature"] = row.pop("rate")
            values = pooled_feature_mse(row["metrics"])
            row["feature_mse_delta"] = {k: values[k]-reference[k] if values[k] is not None and reference[k] is not None else None for k in reference}
    return result

def mask_feature(batch, feature):
    """Remove one input feature across all visits, preserving original targets."""
    from packages.data.schemas import CLINICAL_FEATURE_KEYS
    eligible = ~batch["missing"].bool() & batch["pad_mask"].bool().unsqueeze(-1)
    removed = torch.zeros_like(eligible)
    if feature is not None:
        index = CLINICAL_FEATURE_KEYS.index(feature)
        removed[..., index] = eligible[..., index]
    result = dict(batch)
    result["missing"] = batch["missing"].bool() | removed
    result["features"] = batch["features"].masked_fill(removed, 0)
    return result, int(removed.sum()), int(eligible.sum())

def pooled_feature_mse(report):
    """Pool by valid target count, not equal horizon weights."""
    from packages.data.schemas import CLINICAL_FEATURE_KEYS
    result = {}
    for key in CLINICAL_FEATURE_KEYS:
        items = [r["per_feature"][key] for r in report["rollout"]]
        count = sum(i["count"] for i in items)
        result[key] = sum(i["count"]*i["mse"] for i in items if i["count"])/count if count else None
    return result
