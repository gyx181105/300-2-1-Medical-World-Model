"""Run B-05A without retraining or changing source artifacts."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from packages.training.robustness import evaluate_missingness
from packages.data.calibration_dataset import create_calibration_loader
from packages.training.io import save_json
from scripts.train_observation import resolve_device
from scripts.calibrate_uncertainty import (verify_cohorts, load_uncertainty_model,
    snapshot_weights, verify_weights, verify_normalizer, sha256_file, cohort_fingerprint, read_json)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("artifacts/msp-v01"))
    p.add_argument("--cohorts",type=Path,default=Path("artifacts/mwm-c-data-v01"))
    p.add_argument("--uncertainty",type=Path,default=Path("artifacts/mwm-u-v01"))
    p.add_argument("--out",type=Path,default=Path("artifacts/mwm-b-robustness-v01"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    device = resolve_device(args.device)
    cohorts = verify_cohorts(args.source,args.cohorts,args.uncertainty)
    checkpoint = args.uncertainty / "best.pt"
    digest = sha256_file(checkpoint)
    model, normalizer, _ = load_uncertainty_model(checkpoint,device)
    weights = snapshot_weights(model)
    norm = deepcopy(normalizer.state_dict())
    loader = create_calibration_loader(args.cohorts/"test",normalizer,"test",batch_size=args.batch_size)
    report = evaluate_missingness(model,loader,device,seed=args.seed)
    verify_weights(model,weights)
    verify_normalizer(normalizer,norm)
    if sha256_file(checkpoint)!=digest:
        raise RuntimeError("checkpoint changed")
    for item in cohorts["cohorts"].values():
        root = Path(item["path"])
        if cohort_fingerprint(root,read_json(root/"manifest.json"))!=item["fingerprint"]:
            raise RuntimeError("cohort changed")
    report.update(test_patients=len(loader.dataset),previously_inspected_test=True,
                  source_checkpoint_sha256=digest,integrity_verified=True,
                  future_schedule_policy="observed_schedule_replay")
    json.dumps(report,allow_nan=False)
    args.out.mkdir(parents=True,exist_ok=True)
    save_json(args.out/"config.json",{k:v for k,v in report.items() if k!="scenarios"})
    save_json(args.out/"cohort_report.json",cohorts)
    save_json(args.out/"evaluation.json",report)
    print("Rate     Actual     MSE        CRPS       PICP90     MPIW90     Persistence")
    for row in report["scenarios"]:
        m=row["metrics"]["overall"]
        i=m["intervals"]["90"]
        print(f"{row['rate']:6.0%} {row['actual_added_missing_rate']:9.2%} {m['mse']:10.6f} {m['crps']:10.6f} {i['picp']:10.2%} {i['mpiw']:10.6f} {row['persistence_mse']:10.6f}")
    print("Integrity: PASSED")
    print("Artifacts:",args.out)

if __name__=="__main__":
    main()
