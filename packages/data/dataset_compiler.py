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


def read_payload(path):
    from packages.data.schemas import CLINICAL_FEATURE_KEYS
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "msp-tensor-v1" or payload.get("feature_keys") != list(CLINICAL_FEATURE_KEYS):
        raise ValueError("Unsupported compiled dataset format or features")
    return payload


def load_compiled(path, seed, max_visits, max_patients):
    from packages.data.msp_dataset import MSPDataset
    payload = read_payload(path)
    if payload["seed"] != seed or payload["max_visits"] != max_visits:
        raise ValueError("Dataset seed/max_visits mismatch; compile explicitly")
    if max_patients is not None and payload["max_patients"] != max_patients:
        raise ValueError("Compile a separate subset dataset")
    datasets = {}
    for name in ("train", "val", "test"):
        data = payload["datasets"][name]
        dataset = MSPDataset.__new__(MSPDataset)
        dataset.items = data["items"]
        dataset.excluded_patients = data["excluded_patients"]
        dataset.transition_count = data["transition_count"]
        datasets[name] = dataset
    return datasets, FeatureNormalizer.from_state_dict(payload["normalizer"]), payload["split_ids"]


def save_compiled(path, identity, datasets, normalizer, split_ids, *, seed, max_visits, max_patients):
    from packages.data.schemas import CLINICAL_FEATURE_KEYS
    path = Path(path)
    if path.suffix != ".pt":
        raise ValueError("Output must be a .pt file")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "msp-tensor-v1", "identity": identity,
        "feature_keys": list(CLINICAL_FEATURE_KEYS),
        "seed": seed, "max_visits": max_visits, "max_patients": max_patients,
        "datasets": {name: {"items": ds.items,
                            "excluded_patients": ds.excluded_patients,
                            "transition_count": ds.transition_count}
                     for name, ds in datasets.items()},
        "normalizer": normalizer.state_dict(), "split_ids": split_ids,
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.link(tmp, path)  # atomic publish; never overwrite existing dataset
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path
