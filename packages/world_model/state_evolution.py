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
        obs = ObservationModel(feature_dim=FEATURE_DIM, treatment_dim=TREATMENT_DIM,
            hidden_dim=state["observation.encoder.gru.weight_hh_l0"].shape[1],
            latent_dim=c["latent_dim"])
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
