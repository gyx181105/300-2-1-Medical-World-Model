"""B-05E: paired recent-history truncation benchmark."""
import torch
from packages.training.prediction_metrics import last_observed_values
from packages.training.uncertainty_metrics import summarize_predictions

def truncate_history(history, length):
    if not 1<=length<=history["features"].shape[1]:
        raise ValueError("invalid history length")
    result={k:history[k][:,-length:].clone() for k in ("features","missing","pad_mask","treatment","delta_t")}
    # No earlier history is available: reset first interval to index zero.
    result["delta_t"][:,0]=0
    result["lengths"]=result["pad_mask"].sum(dim=1)
    return result

@torch.no_grad()
def evaluate_history(model, loader, device, lengths=(1,2,3,5,8)):
    """Compare recent history lengths at identical prediction origins."""
    if not lengths or lengths[0]<1 or list(lengths)!=sorted(set(lengths)):
        raise ValueError("lengths must be positive and ascending")
    model.eval()
    max_gap=max(lengths)-1
    buckets={g:{} for g in lengths}
    baseline={g:[0.,0] for g in lengths}
    origins=0
    patients=set()
    for batch in loader:
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        t=batch["features"].shape[1]
        for origin in range(max_gap,t-1):
            horizon=min(model.max_horizon,t-origin-1)
            valid=batch["pad_mask"][:,origin].bool()
            target=batch["features"][:,origin+1:origin+1+horizon]
            observed=(~batch["missing"][:,origin+1:origin+1+horizon].bool()
                      & batch["pad_mask"][:,origin+1:origin+1+horizon].bool().unsqueeze(-1))
            valid=valid & observed.any(dim=(1,2))
            if not valid.any():
                continue
            origins+=int(valid.sum())
            patients.update(pid for pid,ok in zip(batch["patient_ids"],valid.tolist()) if ok)
            history={k:batch[k][valid,:origin+1] for k in ("features","missing","pad_mask","treatment","delta_t")}
            history["lengths"]=history["pad_mask"].sum(dim=1)
            actions=batch["treatment"][valid,origin:origin+horizon]
            dt=batch["delta_t"][valid,origin+1:origin+1+horizon]
            target=target[valid]
            observed=observed[valid]
            for gap in lengths:
                masked=truncate_history(history,gap)
                output=model.forecast(masked,actions,dt)
                anchor=last_observed_values(masked)[:,-1]
                for h in range(1,horizon+1):
                    obs=observed[:,h-1]
                    if not obs.any():
                        continue
                    values=dict(mean=output["mean"][:,h-1],variance=output["variance"][:,h-1],
                                target=target[:,h-1],observed=obs)
                    bucket=buckets[gap].setdefault(h,{k:[] for k in values})
                    for k,v in values.items():
                        bucket[k].append(v.cpu())
                    baseline[gap][0]+=(anchor[obs].double()-target[:,h-1][obs].double()).square().sum().item()
                    baseline[gap][1]+=int(obs.sum())
    if not origins:
        raise RuntimeError("no eligible paired origins")
    rows=[]
    for gap in lengths:
        metrics=summarize_predictions({h:{k:torch.cat(v) for k,v in b.items()} for h,b in buckets[gap].items()})
        rows.append(dict(history_visits=gap,
                         metrics=metrics,persistence_mse=baseline[gap][0]/baseline[gap][1]))
    counts=[(r["horizon"],r["count"]) for r in rows[0]["metrics"]["rollout"]]
    for row in rows:
        if [(r["horizon"],r["count"]) for r in row["metrics"]["rollout"]]!=counts:
            raise RuntimeError("paired target counts changed")
        row["mse_change"]=row["metrics"]["overall"]["mse"]-rows[-1]["metrics"]["overall"]["mse"]
    return dict(model="MWM-B",task="MWM-B-05E",version="0.1.0",research_only=True,
                metric_space="clinical_normalized",target_policy="paired_original_observed",
                eligible_origins=origins,eligible_patients=len(patients),scenarios=rows)
