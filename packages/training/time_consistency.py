"""时间一致性：固定治疗条件、无新观测的确定性隐状态推演。
不代表真实治疗因果效应；不对瞬时干预重复施加作临床解释。
"""
import torch


@torch.no_grad()
def evaluate_time_consistency(model, loader, device, days=(30, 90, 180), steps=3):
    if steps < 2 or not days or any(d <= 0 for d in days):
        raise ValueError("positive days and at least two substeps required")
    model.eval()
    sums = {d: 0.0 for d in days}
    zero_sum = 0.0
    count = 0
    origins = 0
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        states = model.encode_states(batch)
        valid = batch["pad_mask"][:, :-1].bool() & batch["pad_mask"][:, 1:].bool()
        z = states[:, :-1][valid]
        a = batch["treatment"][:, :-1][valid]
        if not z.numel():
            continue
        # 固定同一治疗向量，仅比较数值时间分割。
        zero = model.predict_step(z, a, z.new_zeros(z.shape[0]))
        # MPS 不支持 float64：先转到 CPU 再做高精度累加（与 dynamics_metrics 一致）。
        zero_sum += (zero - z).detach().cpu().double().square().sum().item()
        for d in days:
            direct = model.predict_step(z, a, z.new_full((len(z),), d))
            split = z
            for _ in range(steps):
                split = model.predict_step(split, a, z.new_full((len(z),), d / steps))
            sums[d] += (direct - split).detach().cpu().double().square().sum().item()
        count += z.numel()
        origins += len(z)
    if not count:
        raise ValueError("no valid origins")
    return {"metric_space": "latent", "research_only": True,
            "action_policy": "fixed_observed_action_no_new_observation",
            "origins": origins, "substeps": steps,
            "zero_time_mse": zero_sum / count,
            "scenarios": [{"days": d, "mse": sums[d] / count} for d in days]}
