"""Research-only elapsed-time forecasts from completed MWM-D checkpoints."""
import json
from pathlib import Path
import torch
from packages.data.dataset import FEATURE_DIM, TREATMENT_DIM, FeatureNormalizer, collate_trajectories
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.data.msp_dataset import MSPDataset, load_msp_trajectories, normalize_batch
from packages.world_model.observation import ObservationModel
from packages.world_model.dynamics_model import DynamicsModel
from packages.world_model.inference import WorldModelService


class StateEvolution:
    def __init__(self, checkpoint_path, data_root):
        checkpoint_path = Path(checkpoint_path)
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        c = ck["config"]
        if c["model"] != "MWM-D" or c["feature_keys"] != list(CLINICAL_FEATURE_KEYS):
            raise ValueError("Incompatible MWM-D checkpoint")
        state = ck["model_state"]
        obs_hidden = c.get("observation_hidden_dim")
        if obs_hidden is None:
            # Legacy checkpoints used a fixed GRU observation architecture.
            obs_hidden = state["observation.encoder.gru.weight_hh_l0"].shape[1]
        obs = ObservationModel(feature_dim=FEATURE_DIM, treatment_dim=TREATMENT_DIM,
            hidden_dim=obs_hidden, latent_dim=c["latent_dim"],
            encoder_config=c.get("encoder_config"),
            decoder_config=c.get("decoder_config"))
        self.model = DynamicsModel(obs, hidden_dim=c["hidden_dim"],
            rollout_steps=c["rollout_steps"], dynamics_config=c.get("algorithm"))
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.normalizer = FeatureNormalizer.from_state_dict(ck["normalizer"])
        ids = set(json.loads((checkpoint_path.parent / "splits.json").read_text())["test"])
        self.patients = {p.patient.patient_id: p for p in load_msp_trajectories(data_root)
                         if p.patient.patient_id in ids and len(p.visits) >= 2
                         and p.patient.data_source == "synthetic" and p.patient.research_only}
        self.algorithm = c.get("algorithm", {"type": "mlp"})

    def list_patients(self):
        return [{"patient_id": k, "visits": min(len(p.visits), 24)}
                for k, p in sorted(self.patients.items())]

    @torch.no_grad()
    def forecast(self, patient_id, start_index, days, modality, dose_intensity, mode):
        if days != sorted(set(days)) or not days or days[0] <= 0:
            raise ValueError("Days must be positive, unique and increasing")
        if mode not in ("direct", "sequential"):
            raise ValueError("Unknown forecast mode")
        p = self.patients[patient_id]
        batch = normalize_batch(collate_trajectories([MSPDataset([p])[0]]), self.normalizer)
        if not 0 <= start_index < int(batch["lengths"][0]):
            raise ValueError("Invalid visit index")
        n = start_index + 1
        history = {k: batch[k][:, :n] for k in
                   ("features", "missing", "delta_t", "treatment", "pad_mask")}
        history["lengths"] = torch.tensor([n])
        initial = self.model.encode_states(history)[:, -1]
        action = WorldModelService.action_vector(modality, dose_intensity).unsqueeze(0)
        state, previous = initial, 0
        states = [initial]
        for day in days:
            dt = day if mode == "direct" else day - previous
            state = self.model.predict_step(initial if mode == "direct" else state,
                                            action, torch.tensor([float(dt)]))
            states.append(state)
            previous = day
        decoded = self.model.observation.reconstructor(torch.cat(states, dim=0))
        raw = self.normalizer.inverse_transform(decoded)
        if not torch.isfinite(raw).all():
            raise RuntimeError("Nonfinite prediction")
        return {"research_only": True, "data_source": "synthetic", "algorithm": self.algorithm,
                "mode": mode, "patient_id": patient_id, "start_index": start_index,
                "points": [{"day": day, "features": dict(zip(CLINICAL_FEATURE_KEYS, row.tolist()))}
                           for day, row in zip([0] + days, raw)],
                "warning": "Day zero is reconstructed, not measured. Fixed action is not a causal treatment estimate."}

    @torch.no_grad()
    def replay(self, patient_id, start_index, horizon_days=180):
        p = self.patients[patient_id]
        batch = normalize_batch(collate_trajectories([MSPDataset([p])[0]]), self.normalizer)
        length = int(batch["lengths"][0])
        if not 0 <= start_index < length - 1:
            raise ValueError("Replay requires a subsequent visit")
        n = start_index + 1
        history = {k: batch[k][:, :n] for k in
                   ("features", "missing", "delta_t", "treatment", "pad_mask")}
        history["lengths"] = torch.tensor([n])
        initial = self.model.encode_states(history)[:, -1]
        origin = p.visits[start_index].observation.days_from_index

        def observed(i):
            obs = p.visits[i].observation
            return {"day": obs.days_from_index - origin,
                    "features": {k: None if obs.missing_mask[k] else obs.features[k]
                                 for k in CLINICAL_FEATURE_KEYS}}

        indices = [i for i in range(n, length)
                   if p.visits[i].observation.days_from_index - origin <= horizon_days]
        if not indices:
            raise ValueError("No recorded follow-up within selected horizon")
        state = initial
        states = [initial]
        for i in indices:
            state = self.model.predict_step(state, batch["treatment"][:, i-1],
                                            batch["delta_t"][:, i])
            states.append(state)
        raw = self.normalizer.inverse_transform(
            self.model.observation.reconstructor(torch.cat(states, dim=0)))
        if not torch.isfinite(raw).all():
            raise RuntimeError("Nonfinite prediction")
        actual = [observed(i) for i in indices]
        points = [{"day": day, "features": dict(zip(CLINICAL_FEATURE_KEYS, row.tolist()))}
                  for day, row in zip([0] + [a["day"] for a in actual], raw)]
        # Diagnostic branches are independent of the free-running rollout.
        def encode_prefix(end):
            prefix = {k: batch[k][:, :end] for k in
                      ("features", "missing", "delta_t", "treatment", "pad_mask")}
            prefix["lengths"] = torch.tensor([end])
            return self.model.encode_states(prefix)[:, -1]

        def decode_series(states):
            values = self.normalizer.inverse_transform(
                self.model.observation.reconstructor(torch.cat(states, dim=0)))
            if not torch.isfinite(values).all():
                raise RuntimeError("Nonfinite diagnostic prediction")
            return [{"day": a["day"], "features": dict(zip(CLINICAL_FEATURE_KEYS, row.tolist()))}
                    for a, row in zip(actual, values)]

        one_step = decode_series([
            self.model.predict_step(encode_prefix(i), batch["treatment"][:, i-1],
                                    batch["delta_t"][:, i]) for i in indices])
        reconstruction = decode_series([encode_prefix(i+1) for i in indices])
        baseline = observed(start_index)["features"]
        persistence = [{"day": a["day"], "features": baseline.copy()} for a in actual]
        metrics = {}
        for key in CLINICAL_FEATURE_KEYS:
            errors = [pred["features"][key] - obs["features"][key]
                      for pred, obs in zip(points[1:], actual) if obs["features"][key] is not None]
            metrics[key] = {"count": len(errors),
                            "mae": sum(abs(e) for e in errors)/len(errors) if errors else None,
                            "rmse": (sum(e*e for e in errors)/len(errors))**0.5 if errors else None,
                            "bias": sum(errors)/len(errors) if errors else None}
            m = metrics[key]
            initial_value = baseline[key]
            m["initial_bias"] = points[0]["features"][key] - initial_value if initial_value is not None else None
            baseline_errors = [abs(initial_value - a["features"][key]) for a in actual
                               if initial_value is not None and a["features"][key] is not None]
            b = sum(baseline_errors)/len(baseline_errors) if baseline_errors else None
            for name, series in (("one_step", one_step), ("reconstruction", reconstruction)):
                e = [pred["features"][key] - obs["features"][key]
                     for pred, obs in zip(series, actual) if obs["features"][key] is not None]
                m[name + "_mae"] = sum(abs(v) for v in e)/len(e) if e else None
                m[name + "_rmse"] = (sum(v*v for v in e)/len(e))**0.5 if e else None
            m["baseline_mae"] = b
            m["baseline_count"] = len(baseline_errors)
            m["mae_improvement"] = 1 - m["mae"]/b if b is not None and b > 0 else None
        return {"research_only": True, "data_source": "synthetic", "algorithm": self.algorithm,
                "mode": "replay", "patient_id": patient_id, "start_index": start_index,
                "points": points, "history": [observed(i) for i in range(n)],
                "actual": actual, "metrics": metrics, "persistence": persistence, "one_step": one_step, "reconstruction": reconstruction,
                "warning": "Recorded future actions and visit intervals are supplied for retrospective replay; Rollout never consumes future clinical observations. One-step diagnostics use observed prefixes; reconstruction uses the target visit itself and is not a forecast. Day zero prediction is reconstructed."}
