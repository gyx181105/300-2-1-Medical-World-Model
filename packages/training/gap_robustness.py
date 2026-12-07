"""B-05C: paired trailing visit gaps, preserving time and treatment semantics."""
import torch
from packages.training.prediction_metrics import last_observed_values
from packages.training.uncertainty_metrics import summarize_predictions

def mask_trailing(history, gap):
    """Keep visit timestamps and treatment, mask only clinical observations."""
    if not 0 <= gap < history["features"].shape[1]:
        raise ValueError("gap must leave earlier history")
    result = dict(history)
    result["features"] = history["features"].clone()
    result["missing"] = history["missing"].clone()
    if gap:
        result["features"][:, -gap:] = 0
        result["missing"][:, -gap:] = True
    return result

@torch.no_grad()
def evaluate_gaps(model, loader, device, gaps=(0,1,2,3,5)):
    """Use identical origins for every gap, with observed earlier history.
    Forecast using only prefix observations and recorded future schedules.
    """
    if not gaps or gaps[0]!=0 or list(gaps)!=sorted(set(gaps)):
        raise ValueError("gaps must start at zero and be ascending")
    model.eval()
    max_gap=max(gaps)
    buckets={g:{} for g in gaps}
    baseline={g:[0.,0] for g in gaps}
    removed={g:0 for g in gaps}
    eligible=0
    origins=0
    patients=set()
    for batch in loader:
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        t=batch["features"].shape[1]
        for origin in range(max_gap,t-1):
            horizon=min(model.max_horizon,t-origin-1)
            # Require a genuinely observed earlier visit, not just a padded slot.
            prior=(~batch["missing"][:,:origin-max_gap+1].bool()
                   & batch["pad_mask"][:,:origin-max_gap+1].bool().unsqueeze(-1))
            valid=batch["pad_mask"][:,origin].bool() & prior.any(dim=(1,2))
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
            eligible+=int((~history["missing"].bool()).sum())
            for gap in gaps:
                masked=mask_trailing(history,gap)
                removed[gap]+=int((masked["missing"].bool() & ~history["missing"].bool()).sum())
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
    if not origins or not eligible:
        raise RuntimeError("no eligible paired origins")
    rows=[]
    for gap in gaps:
        metrics=summarize_predictions({h:{k:torch.cat(v) for k,v in b.items()} for h,b in buckets[gap].items()})
        rows.append(dict(gap_visits=gap,actual_added_missing_rate=removed[gap]/eligible,
                         metrics=metrics,persistence_mse=baseline[gap][0]/baseline[gap][1]))
    counts=[(r["horizon"],r["count"]) for r in rows[0]["metrics"]["rollout"]]
    for row in rows:
        if [(r["horizon"],r["count"]) for r in row["metrics"]["rollout"]]!=counts:
            raise RuntimeError("paired target counts changed")
        row["mse_change"]=row["metrics"]["overall"]["mse"]-rows[0]["metrics"]["overall"]["mse"]
    return dict(model="MWM-B",task="MWM-B-05C",version="0.1.0",research_only=True,
                metric_space="clinical_normalized",target_policy="paired_original_observed",
                eligible_origins=origins,eligible_patients=len(patients),scenarios=rows)
