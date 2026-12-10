"""从医院病历书写文本中启发式抽取 CLINICAL_FEATURE_KEYS / 治疗。

定位：试点预览与人工抽检，不是正式生产 ETL。
抽取结果会带 missing_mask、截断标记、证据片段；时间对齐留给后续版本。
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from packages.data.schemas import CLINICAL_FEATURE_KEYS, TreatmentModality

NARRATIVE_FIELDS: tuple[str, ...] = (
    "present_illness_history",
    "auxiliary_exam",
    "chief_complain",
    "surgical_name",
    "description",
    "last_visit_history_of_present_illness",
    "exam_finding",
    "exam_conclusion",
    "imaging_finding",
    "imaging_conclusion",
    "past_history",
)

# 特征 → 正则列表；group(1)=数值，可选截断符写在数值里
_FEATURE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "afp": (
        # 允许「甲胎蛋白 >1210」：比较符既可能贴在数值前，也可能充当冒号
        re.compile(
            r"甲胎蛋白\s*(?:[：:＝=]\s*)?([<>＜＞≥≤]?\s*\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)"
            r"\s*(?:ng/?m[lL]|μg/?L)?"
        ),
        re.compile(
            r"\bAFP\s*(?:[：:＝=]\s*)?([<>＜＞≥≤]?\s*\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)"
            r"\s*(?:ng/?m[lL])?",
            re.I,
        ),
    ),
    "alt": (
        re.compile(
            r"(?:丙氨酸氨基转移酶|谷丙转氨酶|\bALT\b)\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)\s*(?:U/?L)?",
            re.I,
        ),
    ),
    "ast": (
        re.compile(
            r"(?:天门冬氨酸氨基转移酶|天冬氨酸转氨酶|谷草转氨酶|\bAST\b)\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)\s*(?:U/?L)?",
            re.I,
        ),
    ),
    "tbil": (
        re.compile(
            r"总胆红素\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)\s*(?:u?mol/?L|μmol/?L|µmol/?L)?",
            re.I,
        ),
    ),
    "albumin": (
        re.compile(
            r"(?<![直间])白蛋白\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)\s*(?:g/?L)?",
            re.I,
        ),
    ),
    "inr": (
        re.compile(r"\bINR\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)", re.I),
        re.compile(r"国际标准化比值\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)"),
    ),
    "platelet": (
        re.compile(
            r"(?:血小板|\bPLT\b)\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)"
            r"\s*(?:[×xX＊*]\s*10\s*\^?\s*9/?L|×10[⁹9]/L)?",
            re.I,
        ),
    ),
    "creatinine": (
        re.compile(
            r"(?:血?肌酐|\bCrea(?:tinine)?\b|\bCREA\b|\bCr\b)"
            r"\s*[：:＝=]?\s*([<>]?\s*\d+(?:\.\d+)?)"
            r"\s*(?:u?mol/?L|μmol/?L|mg/?dL)?",
            re.I,
        ),
    ),
    "tumor_size_cm": (
        re.compile(r"大小约?\s*(\d+(?:\.\d+)?)\s*cm", re.I),
        re.compile(r"(\d+(?:\.\d+)?)\s*cm[^，。；;]{0,12}(?:占位|结节|肿块|病灶)"),
        re.compile(r"(?:占位|结节|肿块|病灶)[^，。；;]{0,20}?(\d+(?:\.\d+)?)\s*cm"),
    ),
    "tumor_number": (
        re.compile(r"(?:病灶|结节|占位)\s*(\d+)\s*个"),
        re.compile(r"(\d+)\s*个[^，。；;]{0,6}(?:病灶|结节|占位)"),
    ),
}

_TREATMENT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    TreatmentModality.TACE.value: (
        re.compile(r"TACE", re.I),
        re.compile(r"动脉化疗栓塞"),
        re.compile(r"经导管肝动脉栓塞"),
        re.compile(r"肝局部灌注"),
    ),
    TreatmentModality.SYSTEMIC.value: (
        re.compile(r"卡瑞利珠|卡瑞丽珠"),
        re.compile(r"阿帕替尼"),
        re.compile(r"免疫治疗"),
        re.compile(r"靶免"),
        re.compile(r"索拉非尼|仑伐替尼|贝伐珠单抗|阿替利珠"),
        re.compile(r"PD-?1|PD-?L1", re.I),
    ),
    TreatmentModality.ABLATION.value: (
        re.compile(r"消融"),
        re.compile(r"\bRFA\b|\bMWA\b", re.I),
    ),
    TreatmentModality.RESECTION.value: (re.compile(r"肝切除|肝叶切除|手术切除"),),
    TreatmentModality.TARE.value: (
        re.compile(r"TARE|Y90|钇-?90", re.I),
        re.compile(r"放射栓塞"),
    ),
    TreatmentModality.TRANSPLANT.value: (re.compile(r"肝移植"),),
    TreatmentModality.PALLIATIVE.value: (re.compile(r"姑息|支持治疗"),),
    TreatmentModality.OTHER.value: (re.compile(r"放射治疗|放疗"),),
}


@dataclass
class ExtractedValue:
    feature: str
    value: float | None
    raw: str
    censored: str | None  # "<" | ">" | None
    evidence: str
    source_field: str | None = None


@dataclass
class PatientExtraction:
    patient_sn: str
    main_diagnosis: str | None
    age: str | None
    gender: str | None
    features: dict[str, float]
    missing_mask: dict[str, bool]
    extractions: list[ExtractedValue] = field(default_factory=list)
    treatments: list[str] = field(default_factory=list)
    treatment_evidence: dict[str, str] = field(default_factory=dict)
    n_features_observed: int = 0
    coverage: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_sn": self.patient_sn,
            "main_diagnosis": self.main_diagnosis,
            "age": self.age,
            "gender": self.gender,
            "features": self.features,
            "missing_mask": self.missing_mask,
            "extractions": [asdict(e) for e in self.extractions],
            "treatments": self.treatments,
            "treatment_evidence": self.treatment_evidence,
            "n_features_observed": self.n_features_observed,
            "coverage": self.coverage,
            "notes": self.notes,
        }


def _parse_numeric(raw: str) -> tuple[float | None, str | None, str]:
    text = (
        raw.strip()
        .replace("＜", "<")
        .replace("＞", ">")
        .replace("≥", ">")
        .replace("≤", "<")
        .replace(" ", "")
    )
    censored: str | None = None
    if text.startswith(("<", ">")):
        censored = text[0]
        text = text[1:]
    try:
        return float(text), censored, raw.strip()
    except ValueError:
        return None, censored, raw.strip()


def _evidence(text: str, start: int, end: int, pad: int = 24) -> str:
    a = max(0, start - pad)
    b = min(len(text), end + pad)
    return re.sub(r"\s+", " ", text[a:b]).strip()


def extract_from_text(
    text: str,
    *,
    source_field: str | None = None,
) -> tuple[list[ExtractedValue], dict[str, str]]:
    """对单段文本抽取特征与治疗；同一特征保留首次命中。"""
    found: dict[str, ExtractedValue] = {}
    for key in CLINICAL_FEATURE_KEYS:
        for pat in _FEATURE_PATTERNS.get(key, ()):
            m = pat.search(text)
            if not m:
                continue
            value, censored, raw = _parse_numeric(m.group(1))
            if value is None:
                continue
            found[key] = ExtractedValue(
                feature=key,
                value=value,
                raw=raw,
                censored=censored,
                evidence=_evidence(text, m.start(), m.end()),
                source_field=source_field,
            )
            break

    treatments: dict[str, str] = {}
    for modality, patterns in _TREATMENT_PATTERNS.items():
        for pat in patterns:
            m = pat.search(text)
            if m:
                treatments[modality] = _evidence(text, m.start(), m.end())
                break
    return list(found.values()), treatments


def extract_patient_row(row: dict[str, str]) -> PatientExtraction:
    pid = (row.get("patient_sn") or row.get("patient_id") or "unknown").strip()
    field_hits: list[ExtractedValue] = []
    treatment_map: dict[str, str] = {}

    for fname in NARRATIVE_FIELDS:
        chunk = (row.get(fname) or "").strip()
        if not chunk:
            continue
        vals, txs = extract_from_text(chunk, source_field=fname)
        # 按字段扫描：已有特征不覆盖（优先现病史等靠前字段）
        have = {e.feature for e in field_hits}
        for e in vals:
            if e.feature not in have:
                field_hits.append(e)
        for mod, ev in txs.items():
            treatment_map.setdefault(mod, ev)

    features = {k: 0.0 for k in CLINICAL_FEATURE_KEYS}
    missing = {k: True for k in CLINICAL_FEATURE_KEYS}
    notes: list[str] = []
    for e in field_hits:
        features[e.feature] = float(e.value) if e.value is not None else 0.0
        missing[e.feature] = False
        if e.censored:
            notes.append(f"{e.feature} 含截断符 {e.raw}（训练时需特殊编码）")

    observed = sum(1 for k in CLINICAL_FEATURE_KEYS if not missing[k])
    return PatientExtraction(
        patient_sn=pid,
        main_diagnosis=(row.get("main_diagnosis") or None),
        age=(row.get("age") or None),
        gender=(row.get("gender") or row.get("基线_gender") or None),
        features=features,
        missing_mask=missing,
        extractions=field_hits,
        treatments=sorted(treatment_map.keys()),
        treatment_evidence=treatment_map,
        n_features_observed=observed,
        coverage=round(observed / len(CLINICAL_FEATURE_KEYS), 3),
        notes=notes,
    )


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows: list[dict[str, str]] = []
        for raw in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if any(row.values()):
                rows.append(row)
        return rows


def build_extraction_report(csv_path: Path | str) -> dict[str, Any]:
    path = Path(csv_path)
    rows = _load_csv_rows(path)
    patients = [extract_patient_row(r) for r in rows]

    feature_hit_counts = {k: 0 for k in CLINICAL_FEATURE_KEYS}
    treatment_counts: dict[str, int] = {}
    for p in patients:
        for k in CLINICAL_FEATURE_KEYS:
            if not p.missing_mask[k]:
                feature_hit_counts[k] += 1
        for t in p.treatments:
            treatment_counts[t] = treatment_counts.get(t, 0) + 1

    n = len(patients) or 1
    mean_coverage = round(sum(p.coverage for p in patients) / n, 3)

    return {
        "source": str(path),
        "method": "regex_heuristic_v1",
        "research_only": True,
        "disclaimer": (
            "书写文本抽取预览：数值可能来自外院/既往检查，未与 visit_date 对齐；"
            "截断值与单位未做临床校验。不可直接当作金标准训练集。"
        ),
        "n_patients": len(patients),
        "clinical_feature_keys": list(CLINICAL_FEATURE_KEYS),
        "mean_feature_coverage": mean_coverage,
        "feature_hit_counts": feature_hit_counts,
        "feature_hit_rates": {
            k: round(feature_hit_counts[k] / n, 3) for k in CLINICAL_FEATURE_KEYS
        },
        "treatment_counts": treatment_counts,
        "patients": [p.to_dict() for p in patients],
    }
