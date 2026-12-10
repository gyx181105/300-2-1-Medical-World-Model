#!/usr/bin/env python3
"""从医院宽表 CSV 的书写字段抽取 x_t / a_t 预览。

用法:
  PYTHONPATH=. python scripts/extract_hospital_narrative.py \\
    --csv "data_raw/等医生-3 个患者.csv" \\
    --out artifacts/reports/hospital_narrative_extract.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from packages.data.narrative_extract import build_extraction_report
from packages.data.schemas import CLINICAL_FEATURE_KEYS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data_raw/等医生-3 个患者.csv")
    parser.add_argument(
        "--out",
        default="artifacts/reports/hospital_narrative_extract.json",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(f"找不到 CSV: {csv_path}")

    report = build_extraction_report(csv_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 64)
    print("书写信息 → x_t / a_t 抽取预览")
    print("=" * 64)
    print(f"源文件: {report['source']}")
    print(f"患者数: {report['n_patients']}  平均特征覆盖: {report['mean_feature_coverage']:.0%}")
    print(f"说明: {report['disclaimer']}")
    print()
    print("特征命中人数:")
    for key in CLINICAL_FEATURE_KEYS:
        c = report["feature_hit_counts"][key]
        r = report["feature_hit_rates"][key]
        print(f"  {key:16s}  {c}/{report['n_patients']}  ({r:.0%})")
    print()
    print("治疗命中:")
    if report["treatment_counts"]:
        for k, c in sorted(report["treatment_counts"].items(), key=lambda x: -x[1]):
            print(f"  {k}: {c}")
    else:
        print("  （无）")
    print()
    for p in report["patients"]:
        observed = [k for k, m in p["missing_mask"].items() if not m]
        print(
            f"- {p['patient_sn'][:12]}… cov={p['coverage']:.0%} "
            f"obs={observed} tx={p['treatments']}"
        )
        for e in p["extractions"]:
            cen = e["censored"] or ""
            print(f"    {e['feature']:14s} {cen}{e['value']}  «{e['evidence'][:60]}»")
    print("=" * 64)
    print(f"JSON: {out}")


if __name__ == "__main__":
    main()
