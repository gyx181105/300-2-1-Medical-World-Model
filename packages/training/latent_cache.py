
"""
MWM Latent State Cache V0.1

用途：
    MWM-D 训练阶段，预计算冻结 Observation
    输出的患者潜在状态。

设计：
    1. 按 patient_id 保存潜在状态。
    2. 只缓存有效访视，不缓存 padding。
    3. 缓存保存在 CPU 内存。
    4. 训练时根据当前 batch 重新 padding。
    5. 不改变患者顺序、治疗对齐及时间语义。
    6. 每次训练重新构建，不跨实验复用。
"""

from __future__ import annotations

import time

import torch

from torch.nn.utils.rnn import pad_sequence


class LatentStateCache:

    def __init__(self):

        self.states: dict[str, torch.Tensor] = {}

        self.total_visits = 0

        self.build_seconds = 0.0

    @property
    def patient_count(self) -> int:

        return len(self.states)

    @property
    def memory_mb(self) -> float:

        """
        只统计潜在状态 Tensor 的实际字节数。
        不包含 Python 字典等额外开销。
        """

        total_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.states.values()
        )

        return total_bytes / 1_000_000

    @torch.no_grad()
    def build(
        self,
        model,
        loader,
        device,
        split_name: str = "train",
    ):
        """
        使用冻结的 Observation 生成潜在状态。

        注意：
        使用 no_grad 而不是 inference_mode，
        因为缓存 Tensor 后续还需要作为
        Dynamics 反向传播的输入。
        """

        if self.states:
            raise RuntimeError("Cache already initialized")

        if any(
            parameter.requires_grad
            for parameter in model.observation.parameters()
        ):
            raise RuntimeError(
                "Observation must be frozen"
            )

        started = time.perf_counter()

        model.observation.eval()

        print(
            f"[Latent Cache] Building {split_name}",
            flush=True,
        )

        for batch_index, batch in enumerate(loader):

            patient_ids = batch["patient_ids"]

            lengths = batch["lengths"].tolist()

            device_batch = {
                key: (
                    value.to(device)
                    if isinstance(value, torch.Tensor)
                    else value
                )
                for key, value in batch.items()
            }

            # 复用现有 encode_states。
            # 不重新实现历史治疗对齐逻辑。
            states = model.encode_states(
                device_batch
            ).detach().cpu()

            for index, patient_id in enumerate(
                patient_ids
            ):

                if patient_id in self.states:
                    raise RuntimeError(
                        f"Duplicate patient: {patient_id}"
                    )

                length = int(lengths[index])

                # clone 避免保留整个 batch 的底层存储。
                state = states[
                    index, :length
                ].contiguous().clone()

                if not torch.isfinite(state).all():
                    raise RuntimeError(
                        f"Invalid latent state: {patient_id}"
                    )

                self.states[patient_id] = state

                self.total_visits += length

            if (
                (batch_index + 1) % 20 == 0
                or batch_index + 1 == len(loader)
            ):

                print(
                    f"[Latent Cache] {split_name} | "
                    f"{batch_index + 1}/{len(loader)} batches | "
                    f"patients={self.patient_count:,}",
                    flush=True,
                )

        self.build_seconds = (
            time.perf_counter() - started
        )

        if self.patient_count != len(loader.dataset):
            raise RuntimeError(
                "Incomplete latent cache"
            )

        print(
            f"[Latent Cache] {split_name} completed | "
            f"patients={self.patient_count:,} | "
            f"visits={self.total_visits:,} | "
            f"memory={self.memory_mb:.2f} MB | "
            f"time={self.build_seconds:.2f}s",
            flush=True,
        )

        return self

    def get(self, batch: dict) -> torch.Tensor:
        """
        根据当前 batch 的患者顺序，
        恢复 [B, T, latent_dim] 张量。
        """

        patient_ids = batch["patient_ids"]

        lengths = batch["lengths"].tolist()

        items = []

        for patient_id, length in zip(
            patient_ids,
            lengths,
            strict=True,
        ):

            if patient_id not in self.states:
                raise KeyError(
                    f"Patient not cached: {patient_id}"
                )

            state = self.states[patient_id]

            if state.shape[0] != length:
                raise RuntimeError(
                    f"Sequence length mismatch: {patient_id}"
                )

            items.append(state)

        states = pad_sequence(
            items,
            batch_first=True,
            padding_value=0.0,
        )

        if states.shape[:2] != batch["pad_mask"].shape:
            raise RuntimeError(
                "Latent cache padding mismatch"
            )

        return states

    def summary(self) -> dict:

        return {
            "patients": self.patient_count,
            "visits": self.total_visits,
            "memory_mb": self.memory_mb,
            "build_seconds": self.build_seconds,
        }
