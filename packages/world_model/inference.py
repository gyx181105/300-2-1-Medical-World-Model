
"""
完整医疗世界模型推理服务。

加载 MWM-P 完整 checkpoint，
执行 O → D → P 推理。

仅支持当前 MSP V0.1 合成数据。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from packages.data.dataset import (
    FEATURE_DIM,
    TREATMENT_DIM,
    TREATMENT_MODALITIES,
    FeatureNormalizer,
    collate_trajectories,
)

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.data.msp_dataset import (
    MSPDataset,
    load_msp_trajectories,
    normalize_batch,
)

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)

from packages.world_model.prediction_model import (
    PredictionModel,
)

class WorldModelService:

    def __init__(
        self,
        checkpoint_path,
        data_root,
        device="cpu",
        calibration_path=None, #
    ):

        checkpoint_path = Path(
            checkpoint_path
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        run_config = checkpoint["config"]
        probabilistic = run_config["model"] == "MWM-U"
        config = (
            run_config["world_model_config"]
            if probabilistic
            else run_config
        )

        if config["model"] not in ("MWM-P", "MWM-J"):
            raise ValueError("需要 MWM-P 或 MWM-J 完整模型权重")

        if (
            config["model"] == "MWM-J"
            and config.get("prediction_mode") != "residual"
        ):
            raise ValueError("联合模型必须使用残差预测模式")

        if config["feature_keys"] != list(CLINICAL_FEATURE_KEYS):
            raise ValueError("特征顺序不一致")

        self.device = torch.device(device)
        self.config = run_config
        self.normalizer = FeatureNormalizer.from_state_dict(
            checkpoint["normalizer"]
        )

        prediction_mode = config.get("prediction_mode", "absolute")
        if prediction_mode == "residual":
            from packages.world_model.joint_model import JointWorldModel

            if probabilistic:
                # MWM-U wraps a residual joint/world model; reuse J loader via nested config.
                import os
                import tempfile

                from packages.world_model.uncertainty_model import (
                    UncertaintyModel,
                )

                wm_checkpoint = {
                    "config": config,
                    "model_state": {
                        key.removeprefix("world_model."): value
                        for key, value in checkpoint["model_state"].items()
                        if key.startswith("world_model.")
                    },
                    "temporal_normalizer_state": checkpoint.get(
                        "temporal_normalizer_state"
                    ),
                    "epoch": checkpoint.get("epoch"),
                    "normalizer": checkpoint.get("normalizer"),
                }
                fd, tmp_path = tempfile.mkstemp(suffix=".pt")
                os.close(fd)
                try:
                    torch.save(wm_checkpoint, tmp_path)
                    world_model = JointWorldModel.from_checkpoint(tmp_path)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

                self.model = UncertaintyModel(
                    world_model,
                    hidden_dim=run_config["variance_hidden_dim"],
                    max_horizon=run_config["max_horizon"],
                    min_variance=run_config["min_variance"],
                )
                self.model.load_state_dict(
                    checkpoint["model_state"],
                    strict=True,
                )
            else:
                self.model = JointWorldModel.from_checkpoint(
                    checkpoint_path
                )
        elif prediction_mode == "absolute":
            self.model = self._load_absolute_model(checkpoint, config)
        else:
            raise ValueError(f"未知预测模式: {prediction_mode}")

        self.model.to(self.device)
        self.model.eval()

        # MWM-C 可选校准层。
        self.calibrator = None

        if calibration_path is not None:
            if not probabilistic:
                raise ValueError("只有 MWM-U 支持概率校准")

            from packages.world_model.calibration_loader import (
                load_calibration,
            )

            self.calibrator = load_calibration(
                calibration_path=calibration_path,
                checkpoint_path=checkpoint_path,
                expected_horizon=self.model.max_horizon,
                expected_epoch=checkpoint["epoch"],
            )

        # 只开放独立测试集患者。
        splits = json.loads(
            (
                checkpoint_path.parent / "splits.json"
            ).read_text(encoding="utf-8")
        )
        test_ids = set(splits["test"])
        data_root = Path(data_root)

        if data_root.suffix == ".pt":
            from packages.data.dataset_compiler import read_payload

            payload = read_payload(data_root)
            items = []
            for split_name in ("test", "val", "train"):
                split = payload.get("datasets", {}).get(split_name) or {}
                items.extend(split.get("items") or [])
            self.patients = {
                item["patient_id"]: item
                for item in items
                if item["patient_id"] in test_ids
                and int(item["length"]) >= 2
            }
            self._compiled = True
        else:
            trajectories = load_msp_trajectories(data_root)
            self.patients = {
                item.patient.patient_id: item
                for item in trajectories
                if item.patient.patient_id in test_ids
                and len(item.visits) >= 2
            }
            self._compiled = False

        if not self.patients:
            raise ValueError("没有测试集患者")

    @staticmethod
    def _load_absolute_model(checkpoint, config):
        """Legacy absolute MWM-P loader with transformer/temporal support."""
        state = checkpoint["model_state"]
        d_config = config["dynamics_config"]
        encoder_config = config.get("encoder_config") or d_config.get(
            "encoder_config"
        )
        decoder_config = config.get("decoder_config") or d_config.get(
            "decoder_config"
        )
        observation_hidden = (
            d_config.get("observation_hidden_dim")
            or d_config.get("hidden_dim")
            or config.get("hidden_dim")
        )
        gru_key = "dynamics.observation.encoder.gru.weight_hh_l0"
        if observation_hidden is None and gru_key in state:
            observation_hidden = state[gru_key].shape[1]
        if observation_hidden is None:
            raise ValueError("无法确定 observation hidden_dim")

        observation = ObservationModel(
            feature_dim=FEATURE_DIM,
            treatment_dim=TREATMENT_DIM,
            hidden_dim=observation_hidden,
            latent_dim=config["latent_dim"],
            encoder_config=encoder_config,
            decoder_config=decoder_config,
        )

        from packages.world_model.checkpoint_io import (
            attach_temporal_normalizer,
            temporal_enabled,
        )

        obs_cfg = {"encoder_config": encoder_config or {}}
        if checkpoint.get("temporal_normalizer_state") is not None or temporal_enabled(
            obs_cfg
        ):
            if checkpoint.get("temporal_normalizer_state") is not None:
                attach_temporal_normalizer(observation, checkpoint, config=obs_cfg)
            else:
                dyn_path = config.get("dynamics_checkpoint")
                if not dyn_path:
                    raise ValueError(
                        "时间增强已启用，但 checkpoint 缺少 temporal_normalizer_state"
                    )
                dyn_ck = torch.load(
                    Path(dyn_path),
                    map_location="cpu",
                    weights_only=True,
                )
                attach_temporal_normalizer(
                    observation,
                    dyn_ck,
                    config=dyn_ck.get("config") or d_config,
                )

        dynamics = DynamicsModel(
            observation=observation,
            hidden_dim=d_config["hidden_dim"],
            rollout_steps=d_config["rollout_steps"],
            dynamics_config=d_config.get("algorithm"),
        )
        model = PredictionModel(
            dynamics=dynamics,
            hidden_dim=config["hidden_dim"],
            rollout_steps=config["rollout_steps"],
        )
        model.load_state_dict(state, strict=True)
        return model
    # ==================================================
    # 1. 患者列表
    # ==================================================

    def list_patients(self):

        rows = []
        for patient_id, trajectory in sorted(self.patients.items()):
            if self._compiled:
                visits = min(int(trajectory["length"]), 24)
            else:
                visits = min(len(trajectory.visits), 24)
            rows.append({
                "patient_id": patient_id,
                "visits": visits,
                "data_source": "synthetic",
            })
        return rows

    # ==================================================
    # 2. 获取患者原始观测
    # ==================================================

    def get_patient(self, patient_id):

        if patient_id not in self.patients:
            raise KeyError("患者不存在")

        trajectory = self.patients[patient_id]

        if self._compiled:
            batch = collate_trajectories([trajectory])
            days = batch["delta_t"][0].cumsum(0) - batch["delta_t"][0, 0]
            visits = []
            for index, day in enumerate(days):
                visits.append({
                    "index": index,
                    "day": float(day),
                    "features": {
                        key: (
                            None
                            if batch["missing"][0, index, feature_index]
                            else float(batch["features"][0, index, feature_index])
                        )
                        for feature_index, key in enumerate(CLINICAL_FEATURE_KEYS)
                    },
                    "treatments": [
                        modality
                        for modality_index, modality in enumerate(TREATMENT_MODALITIES)
                        if batch["treatment"][0, index, modality_index] > 0
                    ],
                })
            return {
                "patient_id": patient_id,
                "data_source": "synthetic",
                "research_only": True,
                "visits": visits,
            }

        visits = []

        for index, visit in enumerate(
            trajectory.visits[:24]
        ):

            obs = visit.observation

            visits.append({
                "index": index,
                "day": obs.days_from_index,
                "features": {
                    key: (
                        None
                        if obs.missing_mask[key]
                        else obs.features[key]
                    )
                    for key in CLINICAL_FEATURE_KEYS
                },
                "treatments": [
                    item.modality.value
                    for item in visit.treatments
                ],
            })

        return {
            "patient_id": patient_id,
            "data_source": "synthetic",
            "research_only": True,
            "visits": visits,
        }
    # ==================================================
    # 3. 构造治疗条件
    # ==================================================

    @staticmethod
    def action_vector(
        modality,
        dose_intensity=1.0,
    ):

        if modality not in TREATMENT_MODALITIES:

            raise ValueError(
                "未知治疗类型"
            )

        if not 0 <= dose_intensity <= 1:

            raise ValueError(
                "dose_intensity 超出范围"
            )

        action = torch.zeros(
            TREATMENT_DIM
        )

        index = TREATMENT_MODALITIES.index(
            modality
        )

        action[index] = 1.0

        action[-1] = (
            0.0
            if modality == "none"
            else dose_intensity
        )

        return action

    # ==================================================
    # 4. 完整推演
    # ==================================================

    @torch.no_grad()
    def simulate(
        self,
        patient_id,
        start_index,
        horizon=5,
        interval_days=30,
        modality="none",
        mode="replay",
        dose_intensity=1.0,
        interval_method="gaussian",
    ):

        if interval_method not in (
            "gaussian",
            "conformal",
        ):
            raise ValueError("未知预测区间计算方式")

        if interval_method == "conformal":

            if self.calibrator is None:
                raise ValueError(
                    "当前模型未加载有效的校准产物"
                )

            if horizon > self.calibrator.max_horizon:
                raise ValueError("超出校准预测步长")

        if patient_id not in self.patients:
            raise KeyError("患者不存在")

        if not 1 <= horizon <= 5:
            raise ValueError("horizon 必须为1至5")

        if mode not in ["replay", "simulation"]:
            raise ValueError("未知推演模式")

        trajectory = self.patients[patient_id]

        if self._compiled:
            batch = collate_trajectories([trajectory])
        else:
            dataset = MSPDataset(
                [trajectory],
                max_visits=24,
            )
            batch = collate_trajectories(
                [dataset[0]]
            )

        batch = normalize_batch(
            batch,
            self.normalizer,
        )

        length = int(
            batch["lengths"][0].item()
        )

        if not 0 <= start_index < length:

            raise ValueError(
                "预测起点超出患者访视范围"
            )

        context_len = start_index + 1

        # 只保留预测时点之前的观测。
        history = {
            key: batch[key][:, :context_len]
            for key in [
                "features",
                "missing",
                "delta_t",
                "treatment",
                "pad_mask",
            ]
        }

        history["lengths"] = torch.tensor(
            [context_len]
        )

        if mode == "replay":

            available = (
                length - start_index - 1
            )

            if horizon > available:

                raise ValueError(
                    f"剩余访视仅有 {available} 次"
                )

            actions = batch["treatment"][
                :,
                start_index:start_index + horizon,
            ]

            dt = batch["delta_t"][
                :,
                start_index + 1:
                start_index + 1 + horizon,
            ]

        else:

            if not 30 <= interval_days <= 120:

                raise ValueError(
                    "当前仅支持30至120天间隔"
                )

            vector = self.action_vector(
                modality,
                dose_intensity,
            )

            actions = vector.reshape(
                1, 1, -1
            ).repeat(
                1, horizon, 1
            )

            dt = torch.full(
                (1, horizon),
                float(interval_days),
            )

        history = {
            key: value.to(self.device)
            for key, value in history.items()
        }

        output = self.model.forecast(
            history,
            actions.to(self.device),
            dt.to(self.device),
        )

        raw = (
            self.normalizer.inverse_transform(
                output["features"].cpu()
            )[0]
        )

        if not torch.isfinite(raw).all():

            raise RuntimeError(
                "模型输出包含非有限数值"
            )

        latent = output[
            "latent"
        ][0].cpu()

        initial = output[
            "initial_state"
        ][0].cpu()

        if not torch.isfinite(latent).all():
            raise RuntimeError("隐状态异常")

        if not torch.isfinite(initial).all():
            raise RuntimeError("初始状态异常")

        start_day = self.get_patient(patient_id)["visits"][start_index]["day"]

        predictions = []

        day = start_day

        for step in range(horizon):

            day += int(
                dt[0, step].item()
            )

            predictions.append({
                "step": step + 1,
                "day": day,
                "features": {
                    key: float(
                        raw[step, index].item()
                    )
                    for index, key
                    in enumerate(
                        CLINICAL_FEATURE_KEYS
                    )
                },
                "latent": latent[step].tolist(),
            })

        if "variance" in output:

            from packages.world_model.prediction_interval import (
                gaussian_interval,
                inverse_interval,
            )

            mean = output["mean"].cpu()

            variance = output["variance"].cpu()

            if (
                not torch.isfinite(variance).all()
                or (variance <= 0).any()
            ):
                raise RuntimeError("模型预测方差异常")

            std = variance.sqrt()

            for level in (80, 90, 95):

                # Gaussian 和 Conformal 共用同一中心预测。
                if interval_method == "conformal":

                    interval = (
                        self.calibrator.forecast_intervals(
                            mean=mean,
                            std=std,
                            level=level,
                        )
                    )

                else:

                    interval = gaussian_interval(
                        mean=mean,
                        variance=variance,
                        level=level / 100,
                    )

                # AFP 等非线性变换指标必须分别还原上下界。
                bounds = inverse_interval(
                    interval,
                    self.normalizer,
                )

                if (
                    bounds["lower"] > bounds["point"]
                ).any() or (
                    bounds["upper"] < bounds["point"]
                ).any():

                    raise RuntimeError(
                        "预测区间未包含中心预测"
                    )

                for step, item in enumerate(predictions):

                    item.setdefault(
                        "intervals", {}
                    )[str(level)] = {

                        key: {
                            "lower": float(
                                bounds["lower"][
                                    0, step, index
                                ]
                            ),
                            "upper": float(
                                bounds["upper"][
                                    0, step, index
                                ]
                            ),
                        }

                        for index, key in enumerate(
                            CLINICAL_FEATURE_KEYS
                        )
                    }

        patient = self.get_patient(
            patient_id
        )

        # 自定义时间间隔与真实访视可能不同，
        # 因此仅 Replay 模式返回对照目标。
        actual = (
            patient["visits"][
                context_len:
                context_len + horizon
            ]
            if mode == "replay"
            else []
        )

        return {
            "patient_id": patient_id,
            "mode": mode,
            "research_only": True,
            "data_source": "synthetic",
            "model": self.config["model"],
            "model_version": self.config.get(
                "version",
                "0.1.0",
            ),
            "prediction_mode": self.config.get(
                "prediction_mode",
                "absolute",
            ),
            "start_index": start_index,
            "start_day": start_day,
            "horizon": horizon,
            "feature_keys": list(
                CLINICAL_FEATURE_KEYS
            ),
            "history": patient["visits"][
                :context_len
            ],
            "actual": actual,
            "initial_latent": initial.tolist(),
            "predictions": predictions,
            "calibrated": (
                interval_method == "conformal"
                if "variance" in output
                else None
            ),
            "interval_method": (
                interval_method
                if "variance" in output
                else None
            ),
            "calibration_available": (
                self.calibrator is not None
            ),
            "coverage_scope": (
                "patient_all_observed_windows_per_horizon_feature"
                if interval_method == "conformal"
                else (
                    "window_marginal_nominal"
                    if "variance" in output
                    else None
                )
            ),
            "coverage_warning": (
                "患者级覆盖率仅在独立合成队列的既定预测协议下评估，"
                "不保证任意治疗方案、真实患者或跨指标联合覆盖率。"
                if interval_method == "conformal"
                else None
            ),
            "warning": (
                "合成数据科研预测，"
                "不代表真实临床治疗效果。"
            ),
        }
