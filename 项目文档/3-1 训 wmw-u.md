# 从 O+D 训到 MWM-U（Simulation 灰带）

目标：在已有 **MWM-O / MWM-D** 上，接到 **MWM-P → MWM-J → MWM-U**，让 Simulation Lab 能画出预测区间（灰度带）。

本文默认沿用实验 `mwm-v1-candidate-01` 与数据集 `msp-v-10000.pt`。换实验名或数据路径时，全文同步替换即可。

---

## 1. 先弄清依赖

```
MSP 数据
  → MWM-O（观测）      ✅ 已有
  → MWM-D（动力学）    ✅ 已有
  → MWM-P（临床预测头） ← 第 1 步
  → MWM-J（联合微调）   ← 第 2 步
  → MWM-U（方差 / 区间）← 第 3 步 · 出灰带最低条件
  → MWM-C（Conformal）  ← 第 4 步 · 可选
```

| 模型 | 作用 | Simulation 灰带 |
|------|------|-----------------|
| MWM-D | 点预测动力学 | 无 |
| MWM-U | 在冻结点预测上学习方差 | 有（Gaussian） |
| MWM-C | 患者级校准 | 有（Conformal，可选） |

**为何这里没有 `--config xxx.json`？**  
O/D 用 `scripts/train.py --config`；P/J/U 是独立 CLI，超参见命令行参数，结构配置继承上游 `best.pt`（含 temporal / transformer），不必再写一份时间增强 JSON。

**轮数怎么设？** 用 `--epochs` / `--patience`（验证集连续不提升则提前停，不一定跑满）。脚本默认值：

| 阶段 | `--epochs` 默认 | `--patience` 默认 |
|------|-----------------|-------------------|
| P | 100 | 15 |
| J | 50 | 10 |
| U | 100 | 15 |

下文命令已显式写出，可按机器情况改小（如冒烟 `--epochs 5`）。

---

## 2. 固定路径（全文一致）

| 用途 | 路径 |
|------|------|
| 数据 | `artifacts/datasets/msp-v-10000.pt` |
| 已有 D | `artifacts/experiments/mwm-v1-candidate-01/dynamics` |
| P 输出 | `artifacts/mwm-p-v02` |
| J 输出 | `artifacts/mwm-j-v01` |
| U 输出 | `artifacts/mwm-u-v01` |
| 校准数据（可选） | `artifacts/mwm-c-data-v01` |
| 校准产物（可选） | `artifacts/mwm-c-v01` |

硬性规则：

1. 每一步 `--data` / `--source` 必须是**同一份**数据。  
2. `--out` 默认须为空目录；同名重跑请加 `--force`（会清空该目录）。  
3. 上游 `splits.json`、normalizer 会与当前数据核对，不一致会失败。

---

## 3. 第 0 步 · 确认 O/D 已就绪

应存在：

```text
artifacts/experiments/mwm-v1-candidate-01/observation/best.pt
artifacts/experiments/mwm-v1-candidate-01/dynamics/best.pt
artifacts/experiments/mwm-v1-candidate-01/dynamics/splits.json
```

若尚未训练，先见 [3-训练命令.md](3-训练命令.md) 中的 `train.py --config configs/v1.0/mwm-v1-candidate-01.json`。

---

## 4. 第 1 步 · 训 MWM-P（临床预测头）

冻结 O+D，只训预测头。后续 Joint 默认吃 **residual**，因此必须带 `--prediction-mode residual`。

```bash
PYTHONPATH=. python scripts/train_prediction.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --dynamics artifacts/experiments/mwm-v1-candidate-01/dynamics \
  --prediction-mode residual \
  --out artifacts/mwm-p-v02 \
  --epochs 100 \
  --patience 15 \
  --device auto \
  --force
```

产物：`artifacts/mwm-p-v02/best.pt`

> 若报 `KeyError: observation.encoder.gru.weight_hh_l0`：当前 D 是 transformer，需使用已修复的 `PredictionModel.from_dynamics_checkpoint`（走 `load_mwm_d_best`）。拉最新代码后重跑。

---

## 5. 第 2 步 · 训 MWM-J（联合微调）

```bash
PYTHONPATH=. python scripts/train_joint.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --prediction artifacts/mwm-p-v02 \
  --out artifacts/mwm-j-v01 \
  --epochs 50 \
  --patience 10 \
  --device auto \
  --force
```

产物：`artifacts/mwm-j-v01/best.pt`

---

## 6. 第 3 步 · 训 MWM-U（不确定性）

```bash
PYTHONPATH=. python scripts/train_uncertainty.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --joint artifacts/mwm-j-v01 \
  --out artifacts/mwm-u-v01 \
  --epochs 100 \
  --patience 15 \
  --device auto \
  --force
```

产物：`artifacts/mwm-u-v01/best.pt`

到这一步即可在 Simulation 用 **Gaussian** 看到灰带；第 4 步不是最低条件。

---

## 7. 第 4 步 ·（可选）MWM-C Conformal 校准

### 4a 生成独立校准队列

```bash
PYTHONPATH=. python scripts/generate_calibration_data.py \
  --source artifacts/datasets/msp-v-10000.pt \
  --out artifacts/mwm-c-data-v01
```

### 4b 拟合校准

```bash
PYTHONPATH=. python scripts/calibrate_uncertainty.py \
  --source artifacts/datasets/msp-v-10000.pt \
  --uncertainty artifacts/mwm-u-v01 \
  --cohorts artifacts/mwm-c-data-v01 \
  --out artifacts/mwm-c-v01 \
  --device auto
```

产物：`artifacts/mwm-c-v01/calibration.json`（Studio 会按 checkpoint 指纹自动匹配）。

---

## 8. 第 5 步 · 在 Studio 看灰带

1. 确认后端在跑（如 `uvicorn apps.back.studio:app --port 8001`）。  
2. 打开 `http://127.0.0.1:5173/simulation`。  
3. **Model** 选 `mwm-u-v01`（不要选 `experiments/.../dynamics`）。  
4. 选患者 → **Run forecast**。  
5. 区间方法：无校准时用 **Gaussian**；有 MWM-C 后可切 **Conformal**。

若仍无灰带：多半仍选中了 MWM-D（点预测 only）。表里 `90% Lower/Upper` 为 `—` 即未返回 `intervals`。

---

## 9. 常见问题

| 现象 | 处理 |
|------|------|
| `请使用新的空输出目录` | 加 `--force`，或删除该 `--out` / 换新名字 |
| `患者划分与 … 不一致` | `--data` 必须与训 D/P/J 时同一数据集 |
| `需要 MWM-J 联合模型` | 先完成第 2 步再跑 U |
| Simulation 只有点线、无灰带 | Model 改选 `mwm-u-*`，不要选 `.../dynamics` |
| `No matching calibration artifact` | 正常：未做第 4 步时只能用 Gaussian；灰带仍可有 |

---

## 10. 一键命令清单（复制用）

```bash
# P
PYTHONPATH=. python scripts/train_prediction.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --dynamics artifacts/experiments/mwm-v1-candidate-01/dynamics \
  --prediction-mode residual \
  --out artifacts/mwm-p-v02 \
  --epochs 100 \
  --patience 15 \
  --device auto \
  --force

# J
PYTHONPATH=. python scripts/train_joint.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --prediction artifacts/mwm-p-v02 \
  --out artifacts/mwm-j-v01 \
  --epochs 50 \
  --patience 10 \
  --device auto \
  --force

# U（出灰带）
PYTHONPATH=. python scripts/train_uncertainty.py \
  --data artifacts/datasets/msp-v-10000.pt \
  --joint artifacts/mwm-j-v01 \
  --out artifacts/mwm-u-v01 \
  --epochs 100 \
  --patience 15 \
  --device auto \
  --force
```
