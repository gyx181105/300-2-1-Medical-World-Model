"""Compile MSP data before training: python -m scripts.prepare_dataset --data PATH."""
import argparse
from pathlib import Path
from packages.data.dataset_compiler import cache_identity, save_compiled
from packages.data.msp_dataset import create_msp_loaders

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-visits", type=int, default=24)
    parser.add_argument("--max-patients", type=int)
    args = parser.parse_args()
    if not Path(args.data).is_dir():
        parser.error("--data must be the raw JSON directory")
    if Path(args.out).exists():
        parser.error("--out already exists; choose a new dataset version")
    identity = cache_identity(args.data, args.seed, args.max_visits, args.max_patients)
    result = create_msp_loaders(args.data, seed=args.seed,
                                max_visits=args.max_visits,
                                max_patients=args.max_patients,
                                precompute_normalization=False)
    if cache_identity(args.data, args.seed, args.max_visits, args.max_patients) != identity:
        raise RuntimeError("Source changed during compilation")
    path = save_compiled(args.out, identity, result["datasets"], result["normalizer"],
                         result["split_ids"], seed=args.seed, max_visits=args.max_visits,
                         max_patients=args.max_patients)
    print(f"Compiled dataset: {path}", flush=True)
    for name, ds in result["datasets"].items():
        print(f"{name}: {len(ds)} patients, {ds.transition_count} transitions")

if __name__ == "__main__":
    main()
