"""Local, derived MSP tensor cache. Never load untrusted cache files."""
import hashlib
import os
import tempfile
from pathlib import Path

import torch

from packages.data.dataset import FeatureNormalizer
from packages.training.benchmark_provenance import file_sha256, json_sha256

VERSION = 1


def cache_identity(root, seed, max_visits, max_patients):
    from packages.data.msp_dataset import resolve_msp_patient_ids
    root = Path(root).resolve()
    ids = resolve_msp_patient_ids(root, max_patients)
    files = [root / "manifest.json"]
    for patient_id in ids:
        if Path(patient_id).name != patient_id:
            raise ValueError("Invalid patient ID")
        files.append(root / f"{patient_id}.json")
    if any(p.is_symlink() for p in files):
        raise ValueError("Symlinked source unsupported")
    code = Path(__file__).parent
    return json_sha256({
        "version": VERSION, "seed": seed, "max_visits": max_visits,
        "max_patients": max_patients,
        "sources": [(p.name, file_sha256(p)) for p in files],
        "code": [(name, file_sha256(code / name)) for name in
                 ("dataset.py", "msp_dataset.py", "schemas.py", "dataset_compiler.py")],
        "torch": str(torch.__version__),
    })


def cache_path(root, identity):
    return Path(root) / ".compiled" / (identity + ".pt")


def load_compiled(root, identity):
    from packages.data.msp_dataset import MSPDataset
    path = cache_path(root, identity)
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["identity"] != identity:
            return None
        datasets = {}
        for name in ("train", "val", "test"):
            data = payload["datasets"][name]
            dataset = MSPDataset.__new__(MSPDataset)
            dataset.items = data["items"]
            dataset.excluded_patients = data["excluded_patients"]
            dataset.transition_count = data["transition_count"]
            datasets[name] = dataset
        return datasets, FeatureNormalizer.from_state_dict(payload["normalizer"]), payload["split_ids"]
    except Exception as exc:
        print(f"[dataset] cache rejected: {exc}", flush=True)
        return None


def save_compiled(root, identity, datasets, normalizer, split_ids):
    path = cache_path(root, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "identity": identity,
        "datasets": {name: {"items": ds.items,
                            "excluded_patients": ds.excluded_patients,
                            "transition_count": ds.transition_count}
                     for name, ds in datasets.items()},
        "normalizer": normalizer.state_dict(),
        "split_ids": split_ids,
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path
