"""B-05D: descriptive elapsed-time strata, not a causal time intervention."""
import torch
from packages.training.uncertainty_metrics import summarize_predictions
from packages.training.prediction_metrics import last_observed_values

BOUNDS=(30,90,180,365)
LABELS=("<=30","31-90","91-180","181-365",">365")

def elapsed_days(delta_t,horizon):
    if not 1<=horizon<delta_t.shape[1]:
        raise ValueError("invalid horizon")
    days=delta_t.double().cumsum(dim=1)
    return days[:,horizon:]-days[:,:-horizon]

def time_groups(days):
    return torch.bucketize(days.contiguous(),days.new_tensor(BOUNDS),right=False)

@torch.no_grad()
def evaluate_time(model,loader,device):
    model.eval()
    buckets=[{} for _ in LABELS]
    patients=[set() for _ in LABELS]
    windows=[0 for _ in LABELS]
    days_sum=[0. for _ in LABELS]
    total=0
    for batch in loader:
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        states=model.world_model.dynamics.encode_states(batch)
        anchor=last_observed_values(batch)
        for h in range(1,min(model.max_horizon,states.shape[1]-1)+1):
            out=model.predict_windows(batch,states,h)
            observed=out["observed"].bool()
            valid=observed.any(dim=-1)
            days=elapsed_days(batch["delta_t"],h)
            if not torch.isfinite(days[valid]).all() or (days[valid]<=0).any():
                raise ValueError("invalid elapsed time")
            groups=time_groups(days)
            total+=int(observed.sum())
            for i in range(len(LABELS)):
                selected=valid & (groups==i)
                if not selected.any():
                    continue
                windows[i]+=int(selected.sum())
                days_sum[i]+=days[selected].sum().item()
                patients[i].update(pid for pid,ok in zip(batch["patient_ids"],selected.any(dim=1).tolist()) if ok)
                values={k:out[k][selected].cpu() for k in ("mean","variance","target")}
                values["observed"]=observed[selected].cpu()
                values["persistence"]=anchor[:,:-h][selected].cpu()
                bucket=buckets[i].setdefault(h,{k:[] for k in values})
                for k,v in values.items():
                    bucket[k].append(v)
    if not total:
        raise RuntimeError("no valid targets")
    rows=[]
    for i,label in enumerate(LABELS):
        row=dict(time_band=label,windows=windows[i],patients=len(patients[i]),
                 mean_elapsed_days=days_sum[i]/windows[i] if windows[i] else None,
                 metrics=None,persistence_mse=None)
        if buckets[i]:
            predictions={}
            sse=0.
            count=0
            baseline={}
            for h,b in buckets[i].items():
                data={k:torch.cat(v) for k,v in b.items()}
                persistence=data.pop("persistence")
                obs=data["observed"]
                n=int(obs.sum())
                err=(persistence[obs].double()-data["target"][obs].double()).square().sum().item()
                baseline[h]=err/n
                sse+=err
                count+=n
                predictions[h]=data
            row["metrics"]=summarize_predictions(predictions)
            row["persistence_mse"]=sse/count
            for item in row["metrics"]["rollout"]:
                item["persistence_mse"]=baseline[item["horizon"]]
        rows.append(row)
    if sum(r["metrics"]["overall"]["count"] for r in rows if r["metrics"])!=total:
        raise RuntimeError("time strata do not partition targets")
    return dict(model="MWM-B",task="MWM-B-05D",version="0.1.0",research_only=True,
                metric_space="clinical_normalized",target_policy="original_observed",
                time_policy="observed_elapsed_days_no_intervention",total_targets=total,scenarios=rows)
