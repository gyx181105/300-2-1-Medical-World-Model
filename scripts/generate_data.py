"""CLI：生成合成患者轨迹（D03）。

示例：
    PYTHONPATH=. python scripts/generate_data.py --n 50000 --seed 42 --max-visits 24 --out artifacts/msp-v-50000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from packages.data.synthetic_generator import SyntheticGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic HCC trajectories")
    parser.add_argument("--n", type=int, default=50000, help="患者数量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-visits", type=int, default=24)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/msp-v-50000"),
        help="输出目录（每名患者一个 json）",
    )
    args = parser.parse_args()

    if args.n < 1 or not 2 <= args.max_visits <= 24 or args.seed < 0:
        parser.error("Require n >= 1, 2 <= max-visits <= 24, seed >= 0")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is not empty; use a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    generator = SyntheticGenerator(seed=args.seed, max_visits=args.max_visits)
    manifest = []
    visits = transitions = 0
    started = time.monotonic()
    print(f"Generating {args.n:,} patients, max visits={args.max_visits}, seed={args.seed}", flush=True)
    # Generate and serialize one trajectory at a time to bound memory.
    for i in range(args.n):
        traj = generator.generate_one(i)
        path = args.out / f"{traj.patient.patient_id}.json"
        path.write_text(traj.model_dump_json(indent=2), encoding="utf-8")
        manifest.append(traj.patient.patient_id)
        visits += len(traj.visits)
        transitions += max(0, len(traj.visits) - 1)
        if (i + 1) % 1000 == 0 or i + 1 == args.n:
            print(f"{i+1:,}/{args.n:,} | visits={visits:,} | transitions={transitions:,} | {time.monotonic()-started:.1f}s", flush=True)

    temporary = args.out / "manifest.json.tmp"
    temporary.write_text(
        json.dumps(
            {
                "n": len(manifest),
                "seed": args.seed,
                "max_visits": args.max_visits,
                "data_source": "synthetic",
                "research_only": True,
                "patient_ids": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(args.out / "manifest.json")
    print(f"wrote {len(manifest)} trajectories → {args.out}")


if __name__ == "__main__":
    main()
