#!/usr/bin/env python3
"""分析医院宽表 CSV 是否可映射为 MWM 训练轨迹。

对照 packages.data.schemas 的训练契约：
  s_t = (x_t, m_t, a_t, Δt)
  x_t ∈ CLINICAL_FEATURE_KEYS（10 维）
  a_t ∈ TreatmentModality
  每患者需要 ≥2 次带时间戳的访视，才能形成 dynamics 转移。

用法:
  PYTHONPATH=. python scripts/analyze_hospital_csv.py \\
    --csv "data_raw/等医生-3 个患者.csv" \\
    --out artifacts/reports/hospital_csv_feasibility.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from packages.data.schemas import CLINICAL_FEATURE_KEYS, TreatmentModality

TREATMENT_MODALITIES = tuple(m.value for m in TreatmentModality)

# ---------------------------------------------------------------------------
# 医院字段 → 训练特征 的启发式映射（评估用，不是正式 ETL）
# ---------------------------------------------------------------------------

LAB_ALIASES: dict[str, tuple[str, ...]] = {
    "afp": ("甲胎蛋白", "AFP", "afp", "α-FP", "αFP"),
    "alt": ("丙氨酸氨基转移酶", "丙氨酸转氨酶", "ALT", "谷丙"),
    "ast": ("天门冬氨酸氨基转移酶", "天冬氨酸转氨酶", "AST", "谷草"),
    "tbil": ("总胆红素", "总胆红", "TBIL", "TBil"),
    "albumin": ("白蛋白", "Albumin", "ALB", "Alb"),
    "inr": ("国际标准化比值", "INR", "凝血酶原国际标准化比值"),
    "platelet": ("血小板", "PLT", "Platelet"),
    "creatinine": ("肌酐", "CREA", "Creatinine", "肌酐(Cr)", "肌酐（Cr）"),
}

TREATMENT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "tace": (
        re.compile(r"TACE", re.I),
        re.compile(r"动脉化疗栓塞"),
        re.compile(r"肝动脉.*栓塞"),
        re.compile(r"经导管肝动脉栓塞"),
    ),
    "systemic": (
        re.compile(r"卡瑞利珠|卡瑞丽珠"),
        re.compile(r"阿帕替尼"),
        re.compile(r"免疫治疗"),
        re.compile(r"靶免"),
        re.compile(r"索拉非尼|仑伐替尼|贝伐珠单抗|阿替利珠"),
        re.compile(r"PD-?1|PD-?L1", re.I),
    ),
    "ablation": (re.compile(r"消融"), re.compile(r"RFA|MWA", re.I)),
    "resection": (re.compile(r"肝切除|肝叶切除|手术切除"),),
    "tare": (re.compile(r"TARE|Y90|钇-?90", re.I), re.compile(r"放射栓塞")),
    "transplant": (re.compile(r"肝移植"),),
    "palliative": (re.compile(r"姑息|支持治疗|临终"),),
}

TUMOR_SIZE_PATTERNS = (
    re.compile(r"大小约?\s*(\d+(?:\.\d+)?)\s*cm", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*cm[^，。；;]{0,12}(?:占位|结节|肿块|病灶)"),
    re.compile(r"(?:占位|结节|肿块|病灶)[^，。；;]{0,20}?(\d+(?:\.\d+)?)\s*cm"),
)

DATE_FIELDS = (
    "visit_date",
    "admission_time",
    "exam_date",
    "test_time",
    "diagnosis_date",
    "surgery_start_datetime",
    "death_or_last_visit_date",
    "prescribed_time",
    "start_time",
)

NARRATIVE_FIELDS = (
    "present_illness_history",
    "chief_complain",
    "positive_symptom",
    "last_visit_history_of_present_illness",
    "auxiliary_exam",
    "exam_finding",
    "exam_conclusion",
    "imaging_finding",
    "imaging_conclusion",
    "surgical_name",
    "description",
    "main_diagnosis",
    "disease_name",
    "out_diagnosis_name",
    "order_item_name",
    "past_history",
    "personal_history",
)


def _parse_dt(value: str | None) -> datetime | None:
    if not value or not str(value).strip():
        return None
    text = str(value).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
    ):
        try:
            clip = text[:19] if " " in text else text[:10]
            return datetime.strptime(clip, fmt)
        except ValueError:
            continue
    return None


def _load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"CSV 无表头: {path}")
        headers = [(h or "").strip() for h in reader.fieldnames]
        rows: list[dict[str, str]] = []
        for raw in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if not any(row.values()):
                continue
            rows.append(row)
    return headers, rows


def _match_lab_key(item_name: str) -> str | None:
    if not item_name:
        return None
    lowered = item_name.lower()
    for key, aliases in LAB_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lowered:
                return key
    return None


def _find_treatments(text: str) -> set[str]:
    found: set[str] = set()
    if not text:
        return found
    for modality, patterns in TREATMENT_PATTERNS.items():
        if any(p.search(text) for p in patterns):
            found.add(modality)
    return found


def _find_tumor_sizes(text: str) -> list[float]:
    sizes: list[float] = []
    if not text:
        return sizes
    for pat in TUMOR_SIZE_PATTERNS:
        for m in pat.finditer(text):
            try:
                sizes.append(float(m.group(1)))
            except (TypeError, ValueError):
                pass
    return sizes


def _nonempty(row: dict[str, str], *keys: str) -> dict[str, bool]:
    return {k: bool(row.get(k, "").strip()) for k in keys}


def analyze_patient(row: dict[str, str]) -> dict[str, Any]:
    pid = row.get("patient_sn") or row.get("patient_id") or "unknown"
    text_blob = "\n".join(row.get(k, "") for k in NARRATIVE_FIELDS)

    inpatient_ids = [
        x.strip()
        for x in (row.get("inpatient_no_id") or row.get("基线_inpatient_no_id") or "").split(",")
        if x.strip()
    ]
    visit_ids = [x.strip() for x in (row.get("patient_id") or "").split(",") if x.strip()]

    dates = {k: _parse_dt(row.get(k)) for k in DATE_FIELDS}
    dates_present = {k: v.isoformat(sep=" ") for k, v in dates.items() if v is not None}

    lab_item = row.get("item_name") or ""
    lab_key = _match_lab_key(lab_item)
    lab_value = row.get("test_result") or row.get("hybrid_result") or ""

    labs_in_text: dict[str, bool] = {}
    lowered_text = text_blob.lower()
    for key, aliases in LAB_ALIASES.items():
        labs_in_text[key] = any(a.lower() in lowered_text for a in aliases)

    treatments = _find_treatments(text_blob)
    tumor_sizes = _find_tumor_sizes(text_blob)

    direct_features: dict[str, Any] = {k: None for k in CLINICAL_FEATURE_KEYS}
    if lab_key and lab_value:
        try:
            direct_features[lab_key] = float(lab_value)
        except ValueError:
            direct_features[lab_key] = f"unparseable:{lab_value}"
    if tumor_sizes:
        direct_features["tumor_size_cm"] = tumor_sizes[0]

    diagnosis_text = " ".join(
        row.get(k, "")
        for k in (
            "main_diagnosis",
            "disease_name",
            "icd10_name",
            "icd10_code",
            "out_diagnosis_name",
            "last_diagnosis",
        )
    )
    is_hcc = bool(
        re.search(r"肝细胞癌|原发性肝癌|肝癌|C22\.?0", diagnosis_text, re.I)
        or re.search(r"肝细胞癌|原发性肝癌|肝癌", text_blob)
    )
    has_cnlc = bool(re.search(r"CNLC\s*[IVX0-9a-dA-D]+", diagnosis_text + text_blob, re.I))
    has_hbv = bool(re.search(r"乙肝|乙型肝炎|HBsAg|HBV", text_blob + diagnosis_text, re.I))

    return {
        "patient_sn": pid,
        "gender": row.get("gender") or row.get("基线_gender"),
        "age": row.get("age"),
        "visit_type": row.get("visit_type"),
        "main_diagnosis": row.get("main_diagnosis"),
        "is_hcc_like": is_hcc,
        "has_cnlc_stage_text": has_cnlc,
        "has_hbv_etiology_signal": has_hbv,
        "n_inpatient_ids_listed": len(inpatient_ids),
        "n_visit_ids_listed": len(visit_ids),
        "dates_present": dates_present,
        "n_distinct_dates_in_row": len({v.date() for v in dates.values() if v is not None}),
        "lab_on_row": {
            "item_name": lab_item,
            "mapped_feature": lab_key,
            "test_result": lab_value,
            "unit": row.get("unit"),
        },
        "direct_feature_fill": direct_features,
        "labs_mentioned_in_narrative": labs_in_text,
        "treatments_inferred_from_text": sorted(treatments),
        "tumor_size_cm_candidates": tumor_sizes[:5],
        "field_coverage": _nonempty(
            row,
            "gender",
            "birth_date",
            "visit_date",
            "admission_time",
            "chief_complain",
            "present_illness_history",
            "physical_exam",
            "item_name",
            "test_result",
            "surgical_name",
            "disease_name",
            "death",
            "exam_conclusion",
        ),
        "row_looks_like_single_snapshot": True,
    }


def score_feasibility(patients: list[dict[str, Any]], headers: list[str]) -> dict[str, Any]:
    n = len(patients)
    hcc_n = sum(1 for p in patients if p["is_hcc_like"])
    multi_admit = sum(1 for p in patients if p["n_inpatient_ids_listed"] >= 2)

    direct_hits: Counter[str] = Counter()
    text_hits: Counter[str] = Counter()
    treatment_hits: Counter[str] = Counter()
    for p in patients:
        for k, v in p["direct_feature_fill"].items():
            if v is not None and not (isinstance(v, str) and str(v).startswith("unparseable")):
                direct_hits[k] += 1
        for k, present in p["labs_mentioned_in_narrative"].items():
            if present:
                text_hits[k] += 1
        for t in p["treatments_inferred_from_text"]:
            treatment_hits[t] += 1

    requirements = {
        "patient_baseline": {
            "needed": ["patient_id", "sex", "age_at_index", "diagnosis_date"],
            "available_in_csv": {
                "patient_id": "patient_sn" in headers or "patient_id" in headers,
                "sex": "gender" in headers or "基线_gender" in headers,
                "age_at_index": "age" in headers or "birth_date" in headers,
                "diagnosis_date": "visit_date" in headers or "admission_time" in headers,
            },
            "status": "partial_ok",
            "note": "基线人口学与就诊时间基本够用；BCLC/Child-Pugh 需从文本或另表推断，当前无结构化字段。",
        },
        "clinical_features_x_t": {
            "needed": list(CLINICAL_FEATURE_KEYS),
            "direct_fill_rate_per_feature": {
                k: round(direct_hits[k] / n, 3) if n else 0.0 for k in CLINICAL_FEATURE_KEYS
            },
            "narrative_mention_rate_per_feature": {
                k: round(text_hits[k] / n, 3) if n else 0.0 for k in CLINICAL_FEATURE_KEYS
            },
            "status": "blocked_by_export_shape",
            "note": (
                "宽表每患者通常只保留 1 条检验（item_name/test_result），"
                "无法一次填满 10 维 x_t；病史文本里常提到 ALT/AST/AFP 等，说明源 EHR 可能有数据，但本导出未展开为纵向长表。"
            ),
        },
        "treatments_a_t": {
            "needed": list(TREATMENT_MODALITIES),
            "inferred_from_text_counts": dict(treatment_hits),
            "has_surgery_fields": "surgical_name" in headers,
            "status": "partial_ok_if_reshaped",
            "note": "手术字段 + 现病史可识别 TACE / systemic（靶免）；需按时间拆成 visit 级 a_t，并统一 dose_intensity 约定。",
        },
        "longitudinal_delta_t": {
            "patients_with_multi_inpatient_ids": multi_admit,
            "rows_are_one_snapshot_each": all(p["row_looks_like_single_snapshot"] for p in patients),
            "status": "fail_current_export",
            "note": (
                "训练 dynamics 至少需要同一患者 ≥2 次有序访视。"
                "当前 CSV 是「一患者一行」宽表切片；即使 inpatient_no_id 列出多次住院，"
                "行内也只有一组 visit/lab/surgery，不能直接构造轨迹。"
            ),
        },
        "domain_fit": {
            "hcc_like_patients": hcc_n,
            "hcc_rate": round(hcc_n / n, 3) if n else 0.0,
            "status": "good" if hcc_n == n and n > 0 else ("partial" if hcc_n else "poor"),
            "note": "样本域是肝癌/免疫治疗随访，与 MWM HCC 原型高度同域。",
        },
    }

    blockers: list[str] = []
    if requirements["longitudinal_delta_t"]["status"].startswith("fail"):
        blockers.append("导出形态不是纵向轨迹（一患者一行切片）")

    mean_direct = sum(
        requirements["clinical_features_x_t"]["direct_fill_rate_per_feature"].values()
    ) / len(CLINICAL_FEATURE_KEYS)
    if mean_direct < 0.3:
        blockers.append(
            f"10 维临床特征行内直接填充均值仅 {mean_direct:.1%}（需要按 visit 展开检验长表）"
        )
    if n < 10:
        blockers.append(f"样本量仅 {n} 人，远不够训练（合成管线通常 ≥1000）")

    can_train_now = len(blockers) == 0
    can_use_after_etl = requirements["domain_fit"]["status"] in {"good", "partial"}

    verdict = {
        "can_feed_prepare_dataset_now": can_train_now,
        "can_become_training_data_after_etl": can_use_after_etl,
        "blockers": blockers,
        "recommended_next_export": [
            "按患者纵向长表导出：visit 级一行（visit_id, visit_datetime, visit_type）",
            "检验长表：visit_id + item_code/name + value + unit + result_datetime（至少覆盖 AFP/ALT/AST/TBIL/ALB/INR/PLT/Cr）",
            "治疗/医嘱/手术长表：事件时间 + 标准化治疗类型（TACE/消融/切除/系统治疗…）",
            "影像或结构化肿瘤负荷：最大径、病灶数（或从报告 NLP 抽取后人工抽检）",
            "可选：BCLC/CNLC、Child-Pugh、死亡/进展结局事件表",
            "样本量：肝癌队列建议先到数百～数千人，再接入 prepare_dataset / PatientTrajectory",
        ],
        "schema_gap_summary": {
            "have_or_inferable": [
                "patient_sn 可作 patient_id",
                "gender / birth_date / age",
                "HCC 诊断与 HBV 病因信号（文本/ICD）",
                "TACE、靶免等治疗事件（文本+surgery）",
                "死亡标记字段 death / death_or_last_visit_date",
            ],
            "missing_or_collapsed": [
                "多访视时间序列（Δt）",
                "同 visit 下完整 10 维检验向量",
                "结构化 tumor_size_cm / tumor_number",
                "结构化 BCLC / Child-Pugh",
                "标准化 TreatmentModality + dose_intensity",
                "观测可用时间 available_day（检验出报告日）",
            ],
        },
    }
    return {
        "requirements": requirements,
        "verdict": verdict,
        "feature_direct_hits": dict(direct_hits),
        "feature_text_hits": dict(text_hits),
        "treatment_hits": dict(treatment_hits),
    }


def build_report(csv_path: Path, headers: list[str], patients: list[dict[str, Any]]) -> dict[str, Any]:
    scored = score_feasibility(patients, headers)
    return {
        "source": str(csv_path),
        "n_columns": len(headers),
        "n_patients": len(patients),
        "columns": headers,
        "mwm_contract": {
            "clinical_feature_keys": list(CLINICAL_FEATURE_KEYS),
            "treatment_modalities": list(TREATMENT_MODALITIES),
            "state": "s_t = (x_t, m_t, a_t, delta_t)",
            "min_visits_for_dynamics": 2,
        },
        "patients": patients,
        **scored,
    }


def print_human_summary(report: dict[str, Any]) -> None:
    v = report["verdict"]
    print("=" * 64)
    print("附二院合作数据 → MWM 训练可用性分析")
    print("=" * 64)
    print(f"文件: {report['source']}")
    print(f"患者数: {report['n_patients']} | 列数: {report['n_columns']}")
    print()
    print(f"能否直接喂 prepare_dataset: {'是' if v['can_feed_prepare_dataset_now'] else '否'}")
    print(f"经 ETL 重导出后有潜力: {'是' if v['can_become_training_data_after_etl'] else '否'}")
    print()
    if v["blockers"]:
        print("当前阻断项:")
        for b in v["blockers"]:
            print(f"  - {b}")
    print()
    print("域匹配:")
    dom = report["requirements"]["domain_fit"]
    print(
        f"  HCC 样患者 {dom['hcc_like_patients']}/{report['n_patients']} "
        f"({dom['hcc_rate']:.0%}) — {dom['note']}"
    )
    print()
    print("10 维临床特征（行内直接填充人数 / 文本提及人数）:")
    for key in CLINICAL_FEATURE_KEYS:
        d = report["feature_direct_hits"].get(key, 0)
        t = report["feature_text_hits"].get(key, 0)
        print(f"  {key:16s}  direct={d}  narrative={t}")
    print()
    print("从文本/手术推断到的治疗:")
    if report["treatment_hits"]:
        for k, c in sorted(report["treatment_hits"].items(), key=lambda x: -x[1]):
            print(f"  {k}: {c} 人")
    else:
        print("  （无）")
    print()
    print("患者快照:")
    for p in report["patients"]:
        sn = p["patient_sn"]
        sn_short = sn if len(sn) <= 16 else sn[:12] + "…"
        print(
            f"  - {sn_short} age={p['age']} "
            f"dx={p['main_diagnosis']!r} "
            f"住院号数={p['n_inpatient_ids_listed']} "
            f"行内日期数={p['n_distinct_dates_in_row']} "
            f"tx={p['treatments_inferred_from_text']} "
            f"lab={p['lab_on_row']['mapped_feature']}"
        )
    print()
    print("建议下次导出:")
    for i, tip in enumerate(v["recommended_next_export"], 1):
        print(f"  {i}. {tip}")
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data_raw/等医生-3 个患者.csv")
    parser.add_argument("--out", default="artifacts/reports/hospital_csv_feasibility.json")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(f"找不到 CSV: {csv_path}")

    headers, rows = _load_rows(csv_path)
    patients = [analyze_patient(r) for r in rows]
    report = build_report(csv_path, headers, patients)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print_human_summary(report)
    print(f"JSON 报告已写: {out_path}")


if __name__ == "__main__":
    main()
