# 训练数据接口简化 — 2026-12-09

## 为什么改
旧版训练入口自动扫描 JSON、计算缓存键并生成隐藏 .compiled 文件，数据生产与训练职责混合。
新版显式生产一个可命名的 PyTorch .pt 文件，训练配置直接指定该文件。

## 使用
```bash
python -m scripts.prepare_dataset --data artifacts/raw/msp-v-10000 --out artifacts/datasets/msp-v-10000.pt
python -u scripts/train.py --config configs/mwm-transformer-ode-mlp-n10000-v01.json
```
原始 JSON 不变，无需重新生成。输出已存在时拒绝覆盖，请使用新版本文件名。
旧 .compiled 不再使用，可在确认不需要后自行删除。

## 代码变更
- dataset_compiler.py：显式导出、格式版本、特征定义、来源指纹、seed、max_visits、max_patients、患者划分、原始 Tensor 和训练集标准化参数。
- msp_dataset.py：按路径类型读取 .pt 或旧 JSON；不自动编译。保留原有 batch 接口及标准化逻辑。
- prepare_dataset.py：必须指定 --out；编译前后校验来源。
- benchmark_provenance.py：对 .pt 文件本身计算 SHA256；旧 JSON 指纹逻辑不变。
- train.py：接受 .pt 文件路径；10k 配置已切换。

## 兼容性
旧 JSON 配置仍可直接训练，但不再自动缓存。旧缓存格式不能作为新版 .pt 使用。
新文件的 seed/max_visits 必须与训练一致；抽样需单独编译，不在训练时重新抽样。
旧 JSON checkpoint 的数据指纹与新版 .pt 不同，不能直接混用进行严格溯源验证。
标准化后的 Tensor 尚未持久化；训练仍会预计算标准化。
本次未改模型算法、损失、特征维度，也未开发特征工程前端。

## 验收
运行 pytest；对同一来源比较 JSON 与 .pt 的患者划分、normalizer、batch 数值；
运行 O/D 和 benchmark；确认训练不生成 .compiled，缺失文件明确报错。
本次提交尚未在真实运行环境执行测试。
