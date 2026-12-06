
"""
MSP V0.1 PyTorch 训练数据适配器。

设计原则：
1. 复用现有 TrajectoryDataset 张量接口。
2. 先按患者划分训练、验证、测试集。
3. 仅使用训练集拟合标准化参数。
4. 缺失值不允许进入模型输入。
5. 第一版仅支持当天可用的合成患者轨迹。

真实医院数据及复杂时间语义将在后续版本支持。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from packages.data.schemas import PatientTrajectory

from packages.data.dataset import (
    trajectory_to_tensors,
    collate_trajectories,
    compute_feature_normalizer,
    FeatureNormalizer,
)

from packages.data.temporal import (
    build_transition_samples,
)


# ============================================================
# 1. 从 manifest 加载患者轨迹
# ============================================================

def load_msp_trajectories(
    root: str | Path,
) -> list[PatientTrajectory]:

    root = Path(root)

    manifest = json.loads(
        (root / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    patient_ids = manifest["patient_ids"]

    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError("manifest 存在重复患者 ID")

    if manifest["n"] != len(patient_ids):
        raise ValueError("manifest 患者数量不一致")

    trajectories = []

    for patient_id in patient_ids:

        if Path(patient_id).name != patient_id:
            raise ValueError("非法患者 ID")

        path = root / f"{patient_id}.json"

        trajectory = (
            PatientTrajectory.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        )

        if trajectory.patient.patient_id != patient_id:
            raise ValueError(
                f"患者 ID 不一致: {path}"
            )

        trajectories.append(trajectory)

    return trajectories


# ============================================================
# 2. 患者级数据集划分
# ============================================================

def split_patients(
    trajectories: list[PatientTrajectory],
    seed: int = 42,
) -> dict[str, list[PatientTrajectory]]:
    """
    按患者划分 70% / 15% / 15%。

    必须先划分患者，再生成训练样本。
    同一个患者不能同时进入多个数据集。
    """

    ids = [
        item.patient.patient_id
        for item in trajectories
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("患者 ID 重复")

    if len(trajectories) < 10:
        raise ValueError("至少需要10名患者")

    # 先排序再打乱，保证相同队列可复现。
    items = sorted(
        trajectories,
        key=lambda x: x.patient.patient_id,
    )

    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)

    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    return {
        "train": items[:n_train],

        "val": items[
            n_train:n_train + n_val
        ],

        "test": items[
            n_train + n_val:
        ],
    }


# ============================================================
# 3. 最小闭环时间语义校验
# ============================================================

def validate_training_trajectory(
    trajectory: PatientTrajectory,
) -> None:
    """
    当前模型以整条访视序列进行训练。

    第一版仅接受当天可用、治疗作用于下一段
    病程的合成数据，避免错误处理复杂时序。
    """

    patient = trajectory.patient

    if patient.data_source != "synthetic":
        raise ValueError(
            "当前训练适配器仅支持合成数据"
        )

    if not patient.research_only:
        raise ValueError(
            "必须标记为 research_only"
        )

    previous_day = None

    for visit in trajectory.visits:

        obs = visit.observation
        day = obs.days_from_index

        if obs.available_day != day:
            raise ValueError(
                "当前版本要求观测当天可用"
            )

        if previous_day is not None:

            if day <= previous_day:
                raise ValueError(
                    "访视时间必须严格递增"
                )

            if obs.delta_t_days != day - previous_day:
                raise ValueError(
                    "访视时间间隔不一致"
                )

        previous_day = day

        # 现有模型只编码一次访视的主治疗。
        if len(visit.treatments) > 1:
            raise ValueError(
                "当前版本暂不支持同访视多治疗"
            )

        for treatment in visit.treatments:

            if treatment.days_from_index != day:
                raise ValueError(
                    "治疗必须与当前访视对齐"
                )

            if treatment.available_day != day:
                raise ValueError(
                    "治疗必须当天可用"
                )


# ============================================================
# 4. MSP Dataset
# ============================================================

class MSPDataset(Dataset):
    """
    每条样本对应一名患者的纵向轨迹。

    输出保持与现有 HCCWorldModel.forward()
    所需的数据结构一致。
    """

    def __init__(
        self,
        trajectories: list[PatientTrajectory],
        max_visits: int = 24,
    ):

        if max_visits < 2:
            raise ValueError(
                "max_visits 至少为2"
            )

        self.items = []

        self.excluded_patients = []

        self.transition_count = 0

        for trajectory in trajectories:

            validate_training_trajectory(
                trajectory
            )

            # 只有一次访视的患者无法构成
            # 下一状态预测样本。
            if len(trajectory.visits) < 2:

                self.excluded_patients.append(
                    trajectory.patient.patient_id
                )

                continue

            # 复用现有张量转换逻辑。
            item = trajectory_to_tensors(
                trajectory,
                max_visits=max_visits,
            )

            # 关键安全处理：
            # 缺失位置可能仍保存合成器内部真实值。
            # 必须清除这些不可观测信息。
            item["features"] = (
                item["features"].masked_fill(
                    item["missing"],
                    0.0,
                )
            )

            length = int(
                item["length"].item()
            )

            # 校验 MSP 状态转移样本数量。
            samples = build_transition_samples(
                trajectory
            )

            if len(samples) != len(
                trajectory.visits
            ) - 1:

                raise ValueError(
                    "状态转移数量不一致"
                )

            self.transition_count += length - 1

            self.items.append(item)

        if not self.items:
            raise ValueError(
                "没有可用于训练的患者轨迹"
            )

    def __len__(self):

        return len(self.items)

    def __getitem__(self, index):

        return self.items[index]


# ============================================================
# 5. 标准化参数
# ============================================================

def fit_train_normalizer(
    dataset: MSPDataset,
) -> FeatureNormalizer:
    """
    仅允许调用方传入训练集。

    忽略缺失值及 padding，
    复用原有 AFP log1p + z-score 算法。
    """

    batch = collate_trajectories(
        dataset.items
    )

    missing = (
        batch["missing"]
        | (~batch["pad_mask"]).unsqueeze(-1)
    )

    return compute_feature_normalizer(
        batch["features"],
        missing,
        log_afp=True,
    )


def normalize_batch(
    batch: dict,
    normalizer: FeatureNormalizer,
) -> dict:
    """
    标准化之后再次屏蔽缺失位置。

    原始值为0经过 z-score 后不一定还是0，
    所以必须在标准化之后重新执行掩码。
    """

    result = dict(batch)

    missing = (
        batch["missing"]
        | (~batch["pad_mask"]).unsqueeze(-1)
    )

    features = normalizer.transform(
        batch["features"]
    )

    result["features"] = features.masked_fill(
        missing,
        0.0,
    )

    result["missing"] = missing

    return result


# ============================================================
# 6. 创建训练 DataLoader
# ============================================================

def create_msp_loaders(
    root: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    max_visits: int = 24,
) -> dict:

    trajectories = load_msp_trajectories(
        root
    )

    splits = split_patients(
        trajectories,
        seed=seed,
    )

    datasets = {
        name: MSPDataset(
            items,
            max_visits=max_visits,
        )
        for name, items in splits.items()
    }

    # 验证集、测试集不得参与参数拟合。
    normalizer = fit_train_normalizer(
        datasets["train"]
    )

    def collate(items):

        batch = collate_trajectories(items)

        return normalize_batch(
            batch,
            normalizer,
        )

    loaders = {}

    for name, dataset in datasets.items():

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            collate_fn=collate,

            # MVP：先使用单进程加载，
            # 兼容 macOS 和本地调试。
            num_workers=0,

            generator=(
                torch.Generator()
                .manual_seed(seed)
            ),
        )

    split_ids = {
        name: [
            item.patient.patient_id
            for item in items
        ]
        for name, items in splits.items()
    }

    return {
        "datasets": datasets,
        "loaders": loaders,
        "normalizer": normalizer,
        "split_ids": split_ids,
    }
