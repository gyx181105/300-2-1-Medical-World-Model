
"""
MWM-C-01：独立概率校准数据集。负责独立患者生成、随机种子隔离、患者 ID 隔离、队列保存以及冻结标准化参数的数据加载。

设计原则：
1. 不复用原训练、验证及测试患者。
2. 校准队列与最终测试队列相互独立。
3. 复用原始合成器和 MSP 数据协议。
4. 不重新拟合标准化参数。
5. 不修改任何模型权重。
"""

from __future__ import annotations

import json
from pathlib import Path
from functools import partial

from torch.utils.data import DataLoader

from packages.data.synthetic_generator import SyntheticGenerator
from packages.data.schemas import PatientTrajectory
from packages.data.dataset import (
    FeatureNormalizer,
    collate_trajectories,
)
from packages.data.msp_dataset import (
    MSPDataset,
    normalize_batch,
    load_msp_trajectories,
    validate_training_trajectory,
)


# 与现有合成器保持一致的种子派生步长。
SEED_STRIDE = 1_000_003

CALIBRATION_SEED = 202601
TEST_SEED = 202602


def patient_seeds(seed: int, n: int) -> set[int]:
    """计算合成器实际使用的患者级随机种子。"""

    if seed < 0 or n < 1:
        raise ValueError("seed 必须非负，n 必须大于0")

    return {
        seed + i * SEED_STRIDE
        for i in range(n)
    }


def validate_seed_isolation(
    source_seed: int,
    source_n: int,
    calibration_seed: int,
    calibration_n: int,
    test_seed: int,
    test_n: int,
) -> None:
    """
    不仅检查基础 seed 是否不同，
    还检查派生后的患者级 seed 是否重叠。
    """

    source = patient_seeds(source_seed, source_n)

    calibration = patient_seeds(
        calibration_seed,
        calibration_n,
    )

    test = patient_seeds(
        test_seed,
        test_n,
    )

    if source & calibration:
        raise ValueError("原始队列与校准队列种子重叠")

    if source & test:
        raise ValueError("原始队列与测试队列种子重叠")

    if calibration & test:
        raise ValueError("校准与测试队列种子重叠")


def generate_independent_cohort(
    n: int,
    seed: int,
    role: str,
    max_visits: int = 12,
) -> list[PatientTrajectory]:
    """生成指定用途的独立合成患者队列。"""

    if role not in {"calibration", "test"}:
        raise ValueError(f"非法队列用途: {role}")

    if n < 1 or seed < 0 or max_visits < 2:
        raise ValueError("非法队列生成参数")

    generator = SyntheticGenerator(
        seed=seed,
        max_visits=max_visits,
    )

    prefix = {
        "calibration": "SYNCAL",
        "test": "SYNTEST",
    }[role]

    trajectories = []

    for i in range(n):

        trajectory = generator.generate_one(i)

        # 不修改原始生成器，独立队列使用新的 ID。
        trajectory.patient.patient_id = (
            f"{prefix}-{seed}-{i:06d}"
        )

        # 重新进行完整 Schema 校验。
        trajectory = PatientTrajectory.model_validate(
            trajectory.model_dump()
        )

        validate_training_trajectory(trajectory)

        trajectories.append(trajectory)

    return trajectories


def validate_patient_isolation(
    source_ids: list[str],
    calibration_ids: list[str],
    test_ids: list[str],
) -> None:
    """检查三个队列的患者 ID 唯一性及互斥性。"""

    groups = {
        "source": source_ids,
        "calibration": calibration_ids,
        "test": test_ids,
    }

    for name, ids in groups.items():

        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} 存在重复患者")

    source = set(source_ids)
    calibration = set(calibration_ids)
    test = set(test_ids)

    if source & calibration:
        raise ValueError("原始与校准患者重叠")

    if source & test:
        raise ValueError("原始与测试患者重叠")

    if calibration & test:
        raise ValueError("校准与测试患者重叠")


def save_cohort(
    trajectories: list[PatientTrajectory],
    root: str | Path,
    role: str,
    seed: int,
    max_visits: int,
) -> dict:
    """保存为与现有 MSP 兼容的数据目录。"""

    if role not in {"calibration", "test"}:
        raise ValueError("非法队列用途")

    root = Path(root)

    # 禁止静默覆盖已生成的独立测试队列。
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"目录非空，禁止覆盖: {root}"
        )

    ids = [
        item.patient.patient_id
        for item in trajectories
    ]

    if not ids or len(ids) != len(set(ids)):
        raise ValueError("患者列表为空或存在重复")

    for patient_id in ids:
        if Path(patient_id).name != patient_id:
            raise ValueError("非法患者 ID")

    root.mkdir(parents=True, exist_ok=True)

    for item in trajectories:

        path = root / f"{item.patient.patient_id}.json"

        path.write_text(
            item.model_dump_json(indent=2),
            encoding="utf-8",
        )

    manifest = {
        "version": "0.1.0",
        "role": role,
        "n": len(trajectories),
        "seed": seed,
        "max_visits": max_visits,
        "seed_stride": SEED_STRIDE,
        "data_source": "synthetic",
        "research_only": True,
        "patient_ids": ids,
        "observations": sum(
            len(t.visits) for t in trajectories
        ),
        "transitions": sum(
            max(0, len(t.visits) - 1)
            for t in trajectories
        ),
        "eligible_patients": sum(
            len(t.visits) >= 2
            for t in trajectories
        ),
    }

    (root / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return manifest


def frozen_normalizer_collate(
    items: list[dict],
    normalizer: FeatureNormalizer,
) -> dict:
    """只执行标准化转换，不拟合任何新参数。"""

    batch = collate_trajectories(items)

    return normalize_batch(
        batch,
        normalizer,
    )


def create_calibration_loader(
    root: str | Path,
    normalizer: FeatureNormalizer,
    expected_role: str,
    batch_size: int = 32,
    max_visits: int = 24,
) -> DataLoader:
    """
    创建独立校准或测试 DataLoader。

    normalizer 必须由原始 MWM-U checkpoint 加载，
    不允许使用校准或测试数据重新拟合。
    """

    if expected_role not in {"calibration", "test"}:
        raise ValueError("非法队列用途")

    root = Path(root)

    manifest = json.loads(
        (root / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("role") != expected_role:
        raise ValueError("队列用途不匹配")

    trajectories = load_msp_trajectories(root)

    dataset = MSPDataset(
        trajectories,
        max_visits=max_visits,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(
            frozen_normalizer_collate,
            normalizer=normalizer,
        ),
    )
