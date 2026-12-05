# MSP V0.1 医疗状态协议
状态：拟实施规范，尚未修改代码。以 packages/data/schemas.py 为兼容基线。
## 对象
Patient：脱敏 ID、索引日期、年龄、性别、病因、BCLC、Child-Pugh、data_source、research_only。Observation：访视序号、观测日、可用日、特征、缺失掩码、时间间隔。Treatment：发生日、可用日、治疗类别、可选强度。PatientTrajectory：患者、访视序列、已有 outcomes（首期不训练）。
## 字段
现有固定十字段及单位：afp ng/mL；alt、ast U/L；tbil μmol/L；albumin g/L；inr 无量纲；platelet 10^9/L；creatinine mg/dL；tumor_size_cm cm；tumor_number 个。
讨论提出的十五字段为扩展候选：afp、alt、ast、alb、tbil、dbil、creatinine、inr、plt、wbc、hgb、tumor_size、tumor_count、vascular_invasion、metastasis。首期不强制扩维；alb→albumin，plt→platelet，mm→cm 除以10，肌酐 μmol/L→mg/dL 除以88.4；新增五字段待真实数据确认。基础属性 HBV/HCV/肝硬化为候选，不把未知编码为阴性。
## 时间与动作
保留 days_from_index；拟增加 available_day（观测/治疗实际可用日），不得早于事件日。预测截止日仅使用已可用历史。目标观测日严格晚于截止日；间隔按预测起点计算。训练使用区间内真实治疗作为明确条件，推理只能使用已知或指定计划；回顾条件预测与前瞻预测分别报告。治疗事件按实际日期归入区间，不因挂载访视而提前暴露。无记录≠无治疗，需 action_known 掩码。
沿用现有 TreatmentModality 九类：none、ablation、resection、tace、tare、systemic、transplant、palliative、other。讨论中的六类编码仅为候选，靶向/免疫首期映射 systemic，不破坏现有编码。
## 缺失与张量
现有 missing_mask=true 表示缺失；转换到训练 observed_mask=1 表示有效。缺失值填0仅为占位；损失仅在有效目标计算。标准化只拟合训练患者。原始字段数 F=10，现有模型配置 latent_dim=128；模型输入维度以实际 Dataset/config 为准，不硬改为15。建议逻辑张量 observations/mask/delta [B,T,F]，time [B,T,1]，sequence_mask [B,T]，actions [B,T,A]，action_known [B,T,1]，latent [B,T,128]，targets/target_mask [B,T,5]。动作与目标对齐为 t→t+1；padding 不参与损失。
五项预测目标：afp、alt、ast、albumin、tbil。
## 验收
解析、单位转换、缺失、时间顺序、可用时间泄漏、动作区间、张量维度、批量加载、序列化往返均需单测。现有 schema 尚无 available_day，不能宣称已实现防泄漏。先补兼容适配与测试，不另建平行 schema。
