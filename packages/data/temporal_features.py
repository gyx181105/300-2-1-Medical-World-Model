"""Causal temporal covariates. Compute after artificial masking, never before."""
import torch
from packages.data.dataset import TREATMENT_MODALITIES
from packages.data.schemas import CLINICAL_FEATURE_KEYS, TreatmentModality


def build_temporal_features(batch, window=3):
    """Input treatment must be aligned to information available at each visit.
    Returns named (B,T,K) values and validity masks; invalid values are zero.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    x = batch["features"]
    valid = batch["pad_mask"].bool()
    obs = valid.unsqueeze(-1) & ~batch["missing"].bool() & torch.isfinite(x)
    x = x.masked_fill(~obs, 0)
    dt = batch["delta_t"].masked_fill(~valid, 0).clamp_min(0)
    elapsed = dt.cumsum(1) - dt[:, :1]
    B,T,F = x.shape
    last = torch.zeros_like(x[:,0])
    last_time = torch.zeros_like(last)
    seen = torch.zeros_like(last,dtype=torch.bool)
    last_tx = torch.zeros_like(elapsed[:,0])
    seen_tx = torch.zeros_like(last_tx,dtype=torch.bool)
    exposure = torch.zeros_like(last_tx)
    none = TREATMENT_MODALITIES.index(TreatmentModality.NONE.value)
    tx = batch["treatment"]
    active = (tx[..., :len(TREATMENT_MODALITIES)].sum(-1)-tx[...,none] > 0) & valid
    values, masks = [], []
    for t in range(T):
        now = elapsed[:,t,None]
        o = obs[:,t]
        gap = now-last_time
        pair = o & seen & (gap>0)
        change = x[:,t]-last
        a = max(0,t-window+1)
        w = obs[:,a:t+1]
        count = w.sum(1)
        mean = x[:,a:t+1].sum(1)/count.clamp_min(1)
        std = (((x[:,a:t+1]-mean[:,None]).square()*w).sum(1)/count.clamp_min(1)).sqrt()
        age = torch.where(o,torch.zeros_like(gap),gap)
        exposure = exposure + torch.where(active[:,t],tx[:,t,-1],0)
        last_tx = torch.where(active[:,t],elapsed[:,t],last_tx)
        seen_tx = seen_tx | active[:,t]
        v = torch.cat([elapsed[:,t,None],change,change/gap.clamp_min(1e-6),mean,std,age,
                       (elapsed[:,t]-last_tx)[:,None],exposure[:,None]],-1)
        m = torch.cat([valid[:,t,None],pair,pair,count>0,count>1,seen|o,
                       seen_tx[:,None],valid[:,t,None]],-1) & valid[:,t,None]
        values.append(v.masked_fill(~m,0))
        masks.append(m)
        last = torch.where(o,x[:,t],last)
        last_time = torch.where(o,now,last_time)
        seen = seen|o
    names = ["elapsed_days"]+[f"{kind}:{key}" for kind in
        ("delta","rate_per_day","rolling_mean","rolling_std","observation_age_days")
        for key in CLINICAL_FEATURE_KEYS]+["treatment_age_days","cumulative_dose_intensity"]
    return {"values":torch.stack(values,1),"valid":torch.stack(masks,1),"names":names}


def temporal_report(payload, window=3):
    from packages.data.dataset import collate_trajectories
    items = payload["datasets"]["train"]["items"]
    b = collate_trajectories(items)
    # Shift treatment: current visit treatment is not yet available to observation encoder.
    b["treatment"] = torch.cat([torch.zeros_like(b["treatment"][:,:1]),b["treatment"][:,:-1]],1)
    out = build_temporal_features(b,window)
    rows=[]
    visits=int(b["pad_mask"].sum())
    for i,name in enumerate(out["names"]):
        v=out["values"][...,i][out["valid"][...,i]]
        rows.append({"feature":name,"count":v.numel(),"coverage":v.numel()/max(1,visits),
                     "mean":float(v.mean()) if v.numel() else None,
                     "std":float(v.std(unbiased=False)) if v.numel() else None})
    return {"split":"train","window":window,"visits":visits,"rows":rows}
