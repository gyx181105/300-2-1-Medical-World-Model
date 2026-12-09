
"""
MWM Unified Training Entry
医疗世界模型统一训练入口


这段程序的执行原理:

Load Configuration

读取 JSON 配置文件。



Validate Configuration

校验参数类型、算法名称及取值范围。



Preflight

检查数据集及输出目录。



MWM-O Training

训练 Encoder 和 Decoder，生成观测模型权重。



Checkpoint Validation

检查观测模型权重及训练配置。



MWM-D Training

加载并冻结观测模型，训练 Dynamics。



Evaluation & Artifacts

由原训练脚本执行评价，保存模型和实验记录。




使用方式：

    python scripts/train.py \
        --config configs/smoke.json

只训练观测模型：

    python scripts/train.py \
        --config configs/smoke.json \
        --stage observation

只训练动力学模型：

    python scripts/train.py \
        --config configs/smoke.json \
        --stage dynamics

只检查配置，不执行训练：

    python scripts/train.py \
        --config configs/smoke.json \
        --dry-run

覆盖已有同名实验产物后重跑：

    python scripts/train.py \
        --config configs/smoke.json \
        --benchmark \
        --force
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

# ============================================================
# 1. 初始化项目路径
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 允许直接运行 python scripts/train.py，
# 无需手动设置 PYTHONPATH。
# 必须在任何 packages.* import 之前执行。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from packages.data.msp_dataset import (
    create_msp_loaders,
)
from packages.data.diagnostics import (
    diagnose_dataset,
)
from packages.training.config import (
    MWMTrainingConfig,
    load_config,
    build_observation_args,
    build_dynamics_args,
)


# ============================================================
# 2. JSON 文件保存工具
# ============================================================

def save_json(
    path: Path,
    data: dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 先写临时文件，再原子替换。
    # 避免程序异常退出时留下不完整的 JSON。
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


# ============================================================
# 3. 时间记录
# ============================================================

def now() -> str:

    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# 4. 构建训练命令
# ============================================================

def build_command(
    config: MWMTrainingConfig,
    stage: str,
) -> list[str]:

    # 使用当前 Python 解释器，
    # 避免调用到其他虚拟环境。
    python = sys.executable

    if stage == "observation":

        return [
            python,
            str(
                PROJECT_ROOT
                / "scripts/train_observation.py"
            ),
            *build_observation_args(config),
            "--explain",
        ]

    if stage == "dynamics":

        return [
            python,
            str(
                PROJECT_ROOT
                / "scripts/train_dynamics.py"
            ),
            *build_dynamics_args(config),
            "--explain",
        ]

    raise ValueError(
        f"不支持的训练阶段: {stage}"
    )


# ============================================================
# 5. 训练前检查
# ============================================================

def _ensure_under_artifacts(directory: Path) -> Path:
    """Only allow deleting/clearing paths inside PROJECT_ROOT/artifacts."""
    artifacts_root = (PROJECT_ROOT / "artifacts").resolve()
    resolved = directory.resolve()
    if not (
        resolved == artifacts_root
        or resolved.is_relative_to(artifacts_root)
    ):
        raise RuntimeError(
            f"拒绝操作 artifacts 以外的路径: {directory}"
        )
    return resolved


def clear_output_dir(directory: Path) -> None:
    """Remove an existing experiment output directory under artifacts/."""
    resolved = _ensure_under_artifacts(directory)
    if not resolved.exists():
        return
    if not resolved.is_dir():
        raise RuntimeError(f"输出路径不是目录: {directory}")
    print(f"[force] removing {resolved}", flush=True)
    shutil.rmtree(resolved)


def validate_output_dir(
    directory: Path,
    *,
    force: bool = False,
) -> None:
    """
    防止新的训练覆盖历史实验。
    force=True 时清空已有目录，便于同配置重跑。
    """

    if directory.exists():

        if not directory.is_dir():
            raise RuntimeError(
                f"输出路径不是目录: {directory}"
            )

        if any(directory.iterdir()):
            if force:
                clear_output_dir(directory)
                return
            raise RuntimeError(
                f"实验输出目录非空: {directory}\n"
                "请修改 experiment.name，不要覆盖已有训练结果；"
                "或加 --force 清空后重跑。"
            )


def validate_observation_checkpoint(
    config: MWMTrainingConfig,
) -> None:
    """
    动力学训练前，检查观测模型产物。

    这里只检查文件及关键配置。
    权重、患者划分和标准化参数的进一步校验，
    由原有 train_dynamics.py 负责。
    """

    directory = config.resolved_observation_dir
    reuse = config.dynamics.observation_checkpoint is not None

    required = [
        "best.pt",
        "config.json",
        "splits.json",
        "evaluation.json",
    ]

    for filename in required:

        path = directory / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"观测模型产物缺失: {path}"
            )

    saved = json.loads(
        (directory / "config.json").read_text(
            encoding="utf-8"
        )
    )

    # 不允许使用旧时间语义的观测模型
    # 作为新的配置化实验基线。
    if saved.get("treatment_alignment") != "previous_visit":
        raise ValueError(
            "观测模型时间语义不兼容，请重新训练 MWM-O"
        )

    if saved.get("seed") != config.experiment.seed:
        raise ValueError(
            "观测模型随机种子与实验配置不一致"
        )

    encoder = saved.get(
        "encoder_config", {}
    ).get("type")

    decoder = saved.get(
        "decoder_config", {}
    ).get("type")

    if encoder != config.model.encoder.type:
        raise ValueError(
            "观测模型 Encoder 与实验配置不一致"
        )

    if decoder != config.model.decoder.type:
        raise ValueError(
            "观测模型 Decoder 与实验配置不一致"
        )

    if encoder == "transformer":
        for key in ("num_heads", "num_layers", "ffn_dim"):
            if saved["encoder_config"].get(key) != getattr(config.model.encoder, key):
                raise ValueError(f"Transformer checkpoint mismatch: {key}")

    # 复用外部 MWM-O 时，不要求本实验 observation 超参与源 checkpoint 一致。
    if reuse:
        return

    # 检查配置中的观测训练参数是否一致。
    expected = {
        "epochs": config.observation.epochs,
        "batch_size": config.observation.batch_size,
        "lr": config.observation.lr,
        "patience": config.observation.patience,
        "mask_ratio": config.observation.mask_ratio,
    }

    for key, value in expected.items():

        if saved.get(key) != value:
            raise ValueError(
                f"观测训练参数不一致: {key}"
            )


def preflight(
    config: MWMTrainingConfig,
    stages: list[str],
    *,
    force: bool = False,
) -> None:

    data_path = config.data.path
    if data_path.suffix == ".pt":
        if not data_path.is_file():
            raise FileNotFoundError(f"请先编译训练数据集: {data_path}")
    elif not (data_path / "manifest.json").is_file():
        raise FileNotFoundError(f"数据集 manifest 不存在: {data_path}")

    # 在任何训练开始前检查全部目标目录，
    # 防止第一阶段训练结束后才发现第二阶段冲突。
    if "observation" in stages:

        validate_output_dir(
            config.observation_dir,
            force=force,
        )

    if "dynamics" in stages:

        validate_output_dir(
            config.dynamics_dir,
            force=force,
        )

    # 如果只执行动力学训练，
    # 则要求已有兼容的观测模型。
    if stages == ["dynamics"]:

        validate_observation_checkpoint(config)


# ============================================================
# 6. 执行单个训练阶段
# ============================================================

def run_stage(
    config: MWMTrainingConfig,
    stage: str,
) -> None:

    if stage == "dynamics":

        validate_observation_checkpoint(config)

    command = build_command(
        config,
        stage,
    )

    print("\n" + "=" * 60, flush=True)
    print(f"TRAINING STAGE: {stage}", flush=True)
    print("=" * 60, flush=True)

    print(
        shlex.join(command),
        flush=True,
    )

    # 继承当前运行环境。
    env = os.environ.copy()

    existing = env.get("PYTHONPATH")

    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        + (os.pathsep + existing if existing else "")
    )

    # 使用 subprocess 执行现有训练脚本。
    #
    # check=True：
    # 子程序训练失败时立即停止整个训练流程。
    #
    # shell=False：
    # 不经过 shell 解析命令，避免命令注入。
    #
    # -u / PYTHONUNBUFFERED：
    # 实时输出训练日志。
    env["PYTHONUNBUFFERED"] = "1"

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
        shell=False,
    )

    # 检查训练是否实际产生必要文件。
    directory = (
        config.observation_dir
        if stage == "observation"
        else config.dynamics_dir
    )

    required = (
        "best.pt",
        "config.json",
        "history.json",
        "evaluation.json",
        "splits.json",
    )
    missing = [
        name for name in required if not (directory / name).is_file()
    ]
    if missing:
        hint = ""
        if "evaluation.json" in missing and (directory / "history.json").is_file():
            hint = (
                "\nevaluation.json 只在 Observation/Dynamics 完整跑完并做完测试评估后写入。"
                "\n若只看到前几轮 Epoch 就退出，通常是训练被中断、子进程崩溃，或输出目录残留了半成品。"
                f"\n请删除半成品目录后再重跑: {directory}"
            )
        raise RuntimeError(
            "训练产物缺失: "
            + ", ".join(str(directory / name) for name in missing)
            + hint
        )

    print(
        f"\nStage completed: {stage}",
        flush=True,
    )


# ============================================================
# 7. 统一训练生命周期
# ============================================================

def train(
    config: MWMTrainingConfig,
    stages: list[str],
    source_config: Path,
    benchmark: bool = False,
    force: bool = False,
) -> None:

    preflight(config, stages, force=force)

    experiment_dir = config.experiment_dir

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Metadata for this invocation lives under experiments/{name}/meta.
    record_dir = config.experiment_meta_dir

    if record_dir.exists():
        if force:
            clear_output_dir(record_dir)
        else:
            raise RuntimeError(
                f"实验记录目录已存在: {record_dir}\n"
                "请修改 experiment.name，或加 --force 清空后重跑。"
            )

    record_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_json(
        record_dir / "input_config.json",
        json.loads(
            source_config.read_text(
                encoding="utf-8"
            )
        ),
    )

    # 保存填充默认值之后的完整生效配置。
    save_json(
        record_dir / "resolved_config.json",
        config.model_dump(mode="json"),
    )

    status = {
        "experiment": config.experiment.name,
        "research_only": True,
        "status": "running",
        "started_at": now(),
        "finished_at": None,
        "current_stage": None,
        "completed_stages": [],
        "error": None,
    }

    status_path = record_dir / "status.json"

    save_json(status_path, status)

    try:

        for stage in stages:

            status["current_stage"] = stage

            save_json(status_path, status)

            run_stage(config, stage)

            status["completed_stages"].append(
                stage
            )

            save_json(status_path, status)

        if benchmark:
            for stage in stages:
                status["current_stage"] = f"benchmark_{stage}"
                save_json(status_path, status)
                directory = config.observation_dir if stage == "observation" else config.dynamics_dir
                output = config.runtime.output_root / "benchmarks" / f"{directory.name}-val.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists():
                    if force:
                        print(f"[force] removing {output}", flush=True)
                        output.unlink()
                    else:
                        raise RuntimeError(
                            f"Benchmark already exists: {output}\n"
                            "加 --force 可覆盖同名 benchmark。"
                        )
                command = [sys.executable, "-u", str(PROJECT_ROOT / f"scripts/benchmark_{stage}.py"), "--run", str(directory), "--data", str(config.data.path), "--split", "val", "--out", str(output)]
                print("\nBENCHMARK:", shlex.join(command), flush=True)
                env = os.environ.copy()
                env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
                subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
                status["completed_stages"].append(f"benchmark_{stage}")
                save_json(status_path, status)
        if benchmark and "dynamics" in stages and config.data.path.suffix == ".pt":
            status["current_stage"] = "verify_inference"
            save_json(status_path, status)
            from scripts.verify_training_loop import verify
            report = verify(config.dynamics_dir / "best.pt", config.data.path)
            save_json(record_dir / "inference_verification.json", report)
            status["completed_stages"].append("verify_inference")
        status["current_stage"] = None
        status["status"] = "completed"

    except KeyboardInterrupt:

        status["status"] = "interrupted"
        status["error"] = "用户中断训练"

        raise

    except Exception as exc:

        status["status"] = "failed"
        status["error"] = str(exc)

        raise

    finally:

        status["finished_at"] = now()

        save_json(
            status_path,
            status,
        )

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("=" * 60)

    print(
        "Observation:",
        config.observation_dir,
    )

    print(
        "Dynamics:",
        config.dynamics_dir,
    )

    print(
        "Experiment:",
        record_dir,
    )



def run_data_diagnostics(
    config: MWMTrainingConfig,
) -> None:
    """
    使用与实际训练一致的数据加载方式，
    诊断训练集和验证集的临床特征分布。

    暂不查看测试集分布，
    避免根据测试集反复调整训练方案。
    """

    feature_keys = [
        "afp",
        "alt",
        "ast",
        "tbil",
        "albumin",
        "inr",
        "platelet",
        "creatinine",
        "tumor_size_cm",
        "tumor_number",
    ]

    # 复用正式训练的数据加载器。
    data = create_msp_loaders(
        root=config.data.path,
        batch_size=config.observation.batch_size,
        seed=config.experiment.seed,
        max_patients=config.data.max_patients,
    )

    normalizer = data["normalizer"]

    report = {
        "experiment": config.experiment.name,
        "data": str(config.data.path),
        "seed": config.experiment.seed,
        "splits": {},
    }

    for split in ("train", "val"):

        dataset = data["datasets"][split]

        result = diagnose_dataset(
            dataset=dataset,
            feature_keys=feature_keys,
            normalizer=normalizer,
        )

        report["splits"][split] = result

        print("\n" + "=" * 80)
        print(f"DATA DIAGNOSTICS: {split.upper()}")
        print("=" * 80)

        print(
            f"Patients: {result['patients']}"
        )

        print(
            f"Visits: {result['visits']}"
        )

        print(
            f"Excluded patients: "
            f"{result['excluded_patients']}"
        )

        for key, item in result["features"].items():

            raw = item["raw"]

            if raw["count"] == 0:

                print(f"\n{key}: NO VALID DATA")

                continue

            print(f"\n{key.upper()}")

            print(
                f"  Min:     {raw['min']:,.4f}"
            )

            print(
                f"  Max:     {raw['max']:,.4f}"
            )

            print(
                f"  Mean:    {raw['mean']:,.4f}"
            )

            print(
                f"  Median:  {raw['median']:,.4f}"
            )

            print(
                f"  P95:     {raw['p95']:,.4f}"
            )

            print(
                f"  P99:     {raw['p99']:,.4f}"
            )

            print(
                f"  Missing: {raw['missing_rate']:.2%}"
            )

            print(
                f"  Outlier: {raw['outlier_rate']:.2%}"
            )

            print(
                f"  Nonfinite: {raw['nonfinite_count']}"
            )

            share = raw["top_1pct_value_share"]

            if share is not None:

                print(
                    f"  Top 1% Share: {share:.2%}"
                )

    output = (
        config.experiment_dir
        / "data_diagnostics.json"
    )

    save_json(output, report)

    print(f"\nReport saved: {output}")


# ============================================================
# 8. CLI 入口
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="MWM Unified Training Engine"
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON 训练配置文件",
    )

    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "observation",
            "dynamics",
        ],
        default="all",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只展示配置和命令，不执行训练",
    )

    parser.add_argument(
        "--diagnose-data",
        action="store_true",
        help="诊断临床训练数据分布，不执行训练",
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run independent validation benchmarks after training",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="清空同名 mwm-o/mwm-d/experiments/benchmark 产物后重跑（仅限 artifacts/ 内）",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=None,
        help="覆盖配置中的 runtime.device（服务器 GPU 训练用 cuda）",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="仅使用前 N 名患者（按 ID 排序后截断），覆盖配置 data.max_patients",
    )
    args = parser.parse_args()

    # 所有配置中的相对路径统一以项目根目录为准。
    source_config = args.config.resolve()

    os.chdir(PROJECT_ROOT)

    config = load_config(source_config)
    if args.device is not None:
        config.runtime.device = args.device
    if args.max_patients is not None:
        if args.max_patients < 10:
            parser.error("--max-patients 至少为 10")
        config.data.max_patients = args.max_patients

    if args.diagnose_data:
        if args.dry_run:
            parser.error(
                "--diagnose-data 与 --dry-run 不能同时使用"
            )
        run_data_diagnostics(config)
        return

    stages = (
        ["observation", "dynamics"]
        if args.stage == "all"
        else [args.stage]
    )

    # 打印完整生效配置，便于人工检查。
    print(
        json.dumps(
            config.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.dry_run:

        print("\nDRY RUN")

        for stage in stages:

            command = build_command(
                config,
                stage,
            )

            print(
                "\n",
                shlex.join(command),
            )

        # dry-run 不创建实验文件，也不执行训练。
        return

    train(
        config,
        stages,
        source_config,
        benchmark=args.benchmark,
        force=args.force,
    )


if __name__ == "__main__":

    main()
