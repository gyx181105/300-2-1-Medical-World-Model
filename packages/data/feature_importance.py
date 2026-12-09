"""Research-only attribution; fixed targets, validation patients, no retraining."""
import torch
from packages.data.dataset import collate_trajectories, FeatureNormalizer
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.world_model.observation import ObservationModel
from packages.world_model.dynamics_model import DynamicsModel
from packages.training.benchmark_provenance import file_sha256, json_sha256


def load_model(checkpoint, dataset, payload):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    c = ck["config"]
    if c["model"] != "MWM-D" or c["training_dataset_sha256"] != file_sha256(dataset):
        raise ValueError("Checkpoint and dataset must match")
    if c["training_splits_sha256"] != json_sha256(payload["split_ids"]):
        raise ValueError("Split mismatch")
    for k in ("mean", "std"):
        if not torch.equal(ck["normalizer"][k], payload["normalizer"][k]):
            raise ValueError("Normalizer mismatch")
    if ck["normalizer"]["log_afp"] != payload["normalizer"]["log_afp"]:
        raise ValueError("Normalizer mismatch")
    obs = ObservationModel(hidden_dim=c["observation_hidden_dim"], latent_dim=c["latent_dim"],
                           encoder_config=c["encoder_config"], decoder_config=c["decoder_config"])
    model = DynamicsModel(obs, hidden_dim=c["hidden_dim"], rollout_steps=c["rollout_steps"],
                          dynamics_config=c["algorithm"])
    model.load_state_dict(ck["model_state"])
    return model.eval().requires_grad_(False)


def forecast(model, batch, horizon):
    # Bypass no_grad encode_states for differentiable input attribution.
    z = model.observation.encode(model.align_history(batch))
    out = model.predict_windows(batch, z, horizon)
    return model.observation.reconstructor(out["prediction"]), out["valid"]


def analyze_importance(model, payload, horizon=1, limit=64, repeats=3, steps=16, seed=42):
    if not 1 <= horizon <= 5 or not 2 <= limit <= 128 or repeats < 1 or steps < 2:
        raise ValueError("Invalid analysis settings")
    g = torch.Generator().manual_seed(seed)
    items = payload["datasets"]["val"]["items"]
    ids = torch.randperm(len(items), generator=g)[:limit].tolist()
    b = collate_trajectories([items[i] for i in ids])
    x = FeatureNormalizer.from_state_dict(payload["normalizer"]).transform(b["features"])
    observed = b["pad_mask"].unsqueeze(-1).bool() & ~b["missing"].bool()
    x = x.masked_fill(~observed, 0)
    b["features"] = x
    if x.shape[1] <= horizon:
        raise ValueError("Insufficient visits")
    with torch.no_grad():
        pred, valid = forecast(model, b, horizon)
    target = x[:, horizon:].detach()
    mask = observed[:, horizon:] & valid.unsqueeze(-1)
    if not mask.any():
        raise ValueError("No observed targets")
    def loss(p):
        return (p-target).square()[mask].mean()
    base = float(loss(pred))
    rows = []
    # Exchange observed values at matching visit index; keep original missing mask.
    # One donor permutation per repeat, shared across all visit positions.
    for j, key in enumerate(CLINICAL_FEATURE_KEYS):
        scores, changed = [], 0
        for _ in range(repeats):
            perm = torch.randperm(len(ids), generator=g)
            eligible = observed[...,j] & observed[perm,:,j]
            perturbed = x.clone()
            perturbed[...,j] = torch.where(eligible, x[perm,:,j], x[...,j])
            changed += int((eligible & (perturbed[...,j] != x[...,j])).sum())
            with torch.no_grad():
                p, _ = forecast(model, {**b, "features":perturbed}, horizon)
                scores.append(float(loss(p))-base)
        v = torch.tensor(scores)
        rows.append({"feature":key, "permutation_delta":float(v.mean()),
                     "permutation_std":float(v.std(unbiased=False)), "changed":changed})
    # IG of fixed-target clinical MSE relative to zero normalized observed values.
    # Missing masks, time, treatment and targets are held fixed.
    grad = torch.zeros_like(x)
    with torch.enable_grad():
        for i in range(steps+1):
            xi = (x*(i/steps)).detach().requires_grad_(True)
            p, _ = forecast(model, {**b,"features":xi}, horizon)
            gi = torch.autograd.grad(loss(p), xi)[0]
            grad += gi * (0.5 if i in (0,steps) else 1)
    ig = x * grad / steps
    heat = ig.abs().sum(0) / observed.sum(0).clamp_min(1)
    for j,row in enumerate(rows):
        row["ig_abs"] = float(ig[...,j].abs().sum())
    with torch.no_grad():
        zero, _ = forecast(model, {**b,"features":torch.zeros_like(x)}, horizon)
    return {"split":"val", "patients":len(ids), "horizon_visits":horizon,
            "baseline_mse":base, "targets":int(mask.sum()), "rows":rows,
            "heatmap":heat.T.tolist(), "ig_completeness_error":float(ig.sum())-(base-float(loss(zero))),
            "repeats":repeats,"ig_steps":steps,"seed":seed,
            "research_only":True}


def mutual_information(payload, horizon=1, bins=8):
    """Train-only quantile-binned MI in nats, paired observed visits."""
    b = collate_trajectories(payload["datasets"]["train"]["items"])
    x = b["features"]
    valid = b["pad_mask"].bool().unsqueeze(-1) & ~b["missing"].bool() & torch.isfinite(x)
    if not 1 <= horizon < x.shape[1]:
        raise ValueError("Invalid horizon")
    rows = []
    for i, key in enumerate(CLINICAL_FEATURE_KEYS):
        scores, counts = [], []
        for j in range(len(CLINICAL_FEATURE_KEYS)):
            mask = valid[:,:-horizon,i] & valid[:,horizon:,j]
            a, z = x[:,:-horizon,i][mask], x[:,horizon:,j][mask]
            counts.append(int(a.numel()))
            if a.numel() < 32:
                scores.append(None)
                continue
            q = torch.linspace(0,1,bins+1)[1:-1]
            ai = torch.bucketize(a.contiguous(), torch.quantile(a,q).unique())
            zi = torch.bucketize(z.contiguous(), torch.quantile(z,q).unique())
            joint = torch.bincount(ai*bins+zi,minlength=bins*bins).double().reshape(bins,bins)
            joint /= joint.sum()
            expected = joint.sum(1,keepdim=True)*joint.sum(0,keepdim=True)
            nz = joint > 0
            scores.append(float((joint[nz]*(joint[nz]/expected[nz]).log()).sum()))
        rows.append({"feature":key,"mi":scores,"counts":counts})
    return {"split":"train","horizon_visits":horizon,"keys":list(CLINICAL_FEATURE_KEYS),"rows":rows,"bins":bins}
