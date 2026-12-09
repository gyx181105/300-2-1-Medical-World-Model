"""Compile MSP data before training: python -m scripts.prepare_dataset --data PATH."""
import argparse
from packages.data.msp_dataset import create_msp_loaders

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-visits", type=int, default=24)
    parser.add_argument("--max-patients", type=int)
    args = parser.parse_args()
    result = create_msp_loaders(args.data, seed=args.seed,
                                max_visits=args.max_visits,
                                max_patients=args.max_patients,
                                precompute_normalization=False)
    for name, ds in result["datasets"].items():
        print(f"{name}: {len(ds)} patients, {ds.transition_count} transitions")

if __name__ == "__main__":
    main()
