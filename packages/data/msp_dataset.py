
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
import os
import random
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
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


# ============================================================
# 1. 从 manifest 加载患者轨迹
# ============================================================

def _load_one_trajectory(
    root: Path,
    patient_id: str,
) -> PatientTrajectory:
    if Path(patient_id).name != patient_id:
        raise ValueError("非法患者 ID")

    path = root / f"{patient_id}.json"
    trajectory = PatientTrajectory.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    if trajectory.patient.patient_id != patient_id:
        raise ValueError(f"患者 ID 不一致: {path}")
    return trajectory


def resolve_msp_patient_ids(
    root: str | Path,
    max_patients: int | None = None,
) -> list[str]:
    """读取 manifest 中的患者 ID；可选按排序后截断。"""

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

    if max_patients is None:
        return list(patient_ids)

    if max_patients < 10:
        raise ValueError("max_patients 至少为 10")

    # 先按 ID 排序再截断，保证相同 max_patients 可复现。
    return sorted(patient_ids)[:max_patients]


def load_msp_trajectories(
    root: str | Path,
    *,
    workers: int | None = None,
    max_patients: int | None = None,
) -> list[PatientTrajectory]:

    root = Path(root)
    patient_ids = resolve_msp_patient_ids(
        root,
        max_patients=max_patients,
    )

    if not patient_ids:
        return []

    # JSON + Pydantic 校验偏 CPU/IO；默认用多线程吃满读盘带宽。
    # 64 核机器上单线程串行读 1 万个文件会显得“机器没用上”。
    if workers is None:
        cpu = os.cpu_count() or 8
        workers = min(32, max(4, cpu))
    workers = max(1, int(workers))

    if workers == 1 or len(patient_ids) < 64:
        return [
            _load_one_trajectory(root, patient_id)
            for patient_id in patient_ids
        ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        trajectories = list(
            pool.map(
                lambda patient_id: _load_one_trajectory(root, patient_id),
                patient_ids,
            )
        )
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

            # 隐私安全处理：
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

            # 单步转移数 = 访视间隔数；不必每次重建完整 transition 对象。
            expected_transitions = len(trajectory.visits) - 1
            if expected_transitions < 1 or length - 1 != expected_transitions:
                raise ValueError("状态转移数量不一致")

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



class NormalizedMSPDataset(Dataset):
    """
    预计算标准化特征的数据集。

    设计原则：
    1. 不修改原始 MSPDataset。
    2. 保留原始数据，供 Data Diagnostics 使用。
    3. 标准化参数仅来自训练集。
    4. 每个患者只执行一次标准化。
    5. 不改变患者划分及时间语义。
    """

    def __init__(
        self,
        dataset: MSPDataset,
        normalizer: FeatureNormalizer,
    ):
        self.items = []

        with torch.no_grad():

            for item in dataset.items:

                # 浅复制字典，避免修改原始数据集。
                result = dict(item)

                # 只计算一次 AFP log1p 和 z-score。
                features = normalizer.transform(
                    item["features"]
                )

                # 标准化之后重新屏蔽缺失值。
                result["features"] = features.masked_fill(
                    item["missing"].bool(),
                    0.0,
                )

                self.items.append(result)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_normalized_trajectories(items):
    """
    对已经标准化的患者轨迹进行批处理。

    这里只处理变长序列和 padding，
    不再重复执行特征标准化。
    """

    batch = collate_trajectories(items)

    # padding 位置也必须标记为缺失。
    batch["missing"] = (
        batch["missing"]
        | (~batch["pad_mask"]).unsqueeze(-1)
    )

    batch["features"] = batch["features"].masked_fill(
        batch["missing"],
        0.0,
    )

    return batch



# ============================================================
# 6. 创建训练 DataLoader
# ============================================================


def create_msp_loaders(
    root: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    max_visits: int = 24,
    precompute_normalization: bool = True,
    pin_memory: bool = False,
    max_patients: int | None = None,
) -> dict:
    """
    创建 MSP 训练数据加载器。

    precompute_normalization:
        True  = 预计算标准化，减少重复计算。
        False = 使用原有标准化方式，用于对照测试。

    pin_memory:
        CUDA 环境下可开启。
        macOS / CPU 默认关闭。

    max_patients:
        仅加载前 N 名患者（按 ID 排序后截断），便于快速试跑。
    """

    from packages.data.dataset_compiler import cache_identity, load_compiled, save_compiled

    started = last = perf_counter()
    def mark(stage):
        nonlocal last
        now = perf_counter()
        print(f"[dataset] {stage}: {now-last:.3f}s (total {now-started:.3f}s)", flush=True)
        last = now

    identity = cache_identity(root, seed, max_visits, max_patients)
    mark("source fingerprint")
    compiled = load_compiled(root, identity)
    mark("compiled cache lookup")
    if compiled is not None:
        datasets, normalizer, split_ids = compiled
        print("[dataset] compiled cache HIT", flush=True)
    else:
        print("[dataset] compiled cache MISS", flush=True)
        trajectories = load_msp_trajectories(
            root,
            max_patients=max_patients,
        )

        mark('JSON read + validation')
        splits = split_patients(
            trajectories,
            seed=seed,
        )

        mark('patient split')
        datasets = {
            name: MSPDataset(
                items,
                max_visits=max_visits,
            )
            for name, items in splits.items()
        }

        # 保持原有标准化计算方式不变，
        # 避免已有 checkpoint 的标准化参数不一致。
        mark('trajectory validation + tensor conversion')
        normalizer = fit_train_normalizer(
            datasets["train"]
        )

        mark('train normalizer fit')
        split_ids = {
            name: [
                item.patient.patient_id
                for item in items
            ]
            for name, items in splits.items()
        }

        # Tensor 数据集已经建立，
        # 释放原始 Pydantic 轨迹对象的引用。
        del trajectories
        del splits

        if cache_identity(root, seed, max_visits, max_patients) != identity:
            raise RuntimeError("Dataset changed during compilation")
        try:
            save_compiled(root, identity, datasets, normalizer, split_ids)
        except OSError as exc:
            print(f"[dataset] cache write skipped: {exc}", flush=True)
        mark("compiled cache write")

    def original_collate(items):

        batch = collate_trajectories(items)

        return normalize_batch(
            batch,
            normalizer,
        )

    if precompute_normalization:

        loader_datasets = {
            name: NormalizedMSPDataset(
                dataset,
                normalizer,
            )
            for name, dataset in datasets.items()
        }

        collate_fn = collate_normalized_trajectories

    else:

        loader_datasets = datasets
        collate_fn = original_collate

    mark('normalization preparation')
    loaders = {}

    for name, dataset in loader_datasets.items():

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=pin_memory,
            generator=(
                torch.Generator()
                .manual_seed(seed)
            ),
        )

    mark('DataLoader creation')
    return {
        # 保留原始数据集，兼容 Diagnostics。
        "datasets": datasets,
        "loaders": loaders,
        "normalizer": normalizer,
        "split_ids": split_ids,
    }

