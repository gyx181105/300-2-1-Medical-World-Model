"""Research-only MWM-D inference using validation trajectories."""
from pathlib import Path
import torch
from packages.data.dataset import FeatureNormalizer, collate_trajectories, TREATMENT_MODALITIES
from packages.data.dataset_compiler import read_payload
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.training.benchmark_provenance import file_sha256, json_sha256
from packages.world_model.checkpoint_io import load_mwm_d_best
from packages.world_model.inference import WorldModelService


class DynamicsInference:
    def __init__(self, checkpoint, dataset):
        self.model, ck = load_mwm_d_best(checkpoint)
        self.config = ck["config"]
        if self.config["training_dataset_sha256"] != file_sha256(dataset):
            raise ValueError("Dataset fingerprint mismatch")
        payload = read_payload(dataset)
        if self.config["training_splits_sha256"] != json_sha256(payload["split_ids"]):
            raise ValueError("Split mismatch")
        for key in ("mean", "std"):
            if not torch.equal(ck["normalizer"][key], payload["normalizer"][key]):
                raise ValueError("Normalizer mismatch")
        if ck["normalizer"]["log_afp"] != payload["normalizer"]["log_afp"]:
            raise ValueError("AFP normalization mismatch")
        self.normalizer = FeatureNormalizer.from_state_dict(ck["normalizer"])
        self.patients = {x["patient_id"]: x for x in payload["datasets"]["val"]["items"] if x["length"] >= 2}
        if not self.patients:
            raise ValueError("No validation patients")

    def list_patients(self):
        return [{"patient_id": k, "visits": int(v["length"]), "data_source": "synthetic"}
                for k, v in sorted(self.patients.items())]

    def get_patient(self, patient_id):
        b = collate_trajectories([self.patients[patient_id]])
        days = b["delta_t"][0].cumsum(0) - b["delta_t"][0, 0]
        visits = []
        for i, day in enumerate(days):
            visits.append({"index": i, "day": float(day),
                "features": {k: None if b["missing"][0,i,j] else float(b["features"][0,i,j])
                             for j,k in enumerate(CLINICAL_FEATURE_KEYS)},
                "treatments": [k for j,k in enumerate(TREATMENT_MODALITIES) if b["treatment"][0,i,j] > 0]})
        return {"patient_id": patient_id, "visits": visits, "research_only": True,
                "data_source": "synthetic", "split": "val"}

    @torch.no_grad()
    def simulate(self, patient_id, start_index, horizon=5, interval_days=30,
                 modality="none", mode="replay", dose_intensity=1.0, interval_method="gaussian"):
        if interval_method != "gaussian" or not 1 <= horizon <= 5:
            raise ValueError("MWM-D supports point forecasts, horizon 1–5")
        b = collate_trajectories([self.patients[patient_id]])
        n = int(b["lengths"][0])
        if not 0 <= start_index < n:
            raise ValueError("Invalid start index")
        end = start_index + 1
        history = {k: b[k][:,:end] for k in ("features","missing","delta_t","treatment","pad_mask")}
        history["lengths"] = torch.tensor([end])
        history["features"] = self.normalizer.transform(history["features"]).masked_fill(history["missing"].bool(),0)
        if mode == "replay":
            if end+horizon > n:
                raise ValueError("Insufficient future visits")
            actions = b["treatment"][:,start_index:start_index+horizon]
            dt = b["delta_t"][:,end:end+horizon]
        elif mode == "simulation":
            if not 30 <= interval_days <= 120:
                raise ValueError("Invalid interval")
            actions = WorldModelService.action_vector(modality,dose_intensity).reshape(1,1,-1).repeat(1,horizon,1)
            dt = torch.full((1,horizon),float(interval_days))
        else:
            raise ValueError("Invalid mode")
        initial = self.model.encode_states(history)[:,-1]
        latent = self.model.rollout(initial,actions,dt)
        raw = self.normalizer.inverse_transform(self.model.observation.reconstructor(latent))[0]
        if not all(torch.isfinite(x).all() for x in (initial,latent,raw)):
            raise RuntimeError("Nonfinite forecast")
        visits = self.get_patient(patient_id)["visits"]
        day = start_day = visits[start_index]["day"]
        predictions = []
        for i in range(horizon):
            day = visits[end+i]["day"] if mode == "replay" else day+float(dt[0,i])
            predictions.append({"step":i+1,"day":day,"features":dict(zip(CLINICAL_FEATURE_KEYS,raw[i].tolist())),
                                "latent":latent[0,i].tolist()})
        return {"patient_id":patient_id,"mode":mode,"model":"MWM-D","start_day":start_day,
                "history":visits[:end],"actual":visits[end:end+horizon] if mode=="replay" else [],
                "initial_latent":initial[0].tolist(),"predictions":predictions,
                "research_only":True,"data_source":"synthetic","split":"val",
                "warning":"合成验证集条件预测；回放使用实际后续治疗和时间间隔，不代表真实临床疗效。"}
