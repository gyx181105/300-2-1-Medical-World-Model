"""Content fingerprints for evaluation provenance, not retroactive training proof."""
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def dataset_sha256(root):
    root = Path(root)
    files = sorted(root.rglob("*.json"))
    if not files or not (root / "manifest.json").is_file():
        raise ValueError("Dataset manifest or JSON files missing")
    if any(p.is_symlink() for p in files):
        raise ValueError("Symlinked dataset files are unsupported")
    return json_sha256([(p.relative_to(root).as_posix(), file_sha256(p)) for p in files])


def observation_sha256(state):
    """Hash the frozen observation tensors embedded in the actual dynamics checkpoint."""
    digest = hashlib.sha256()
    keys = sorted(k for k in state if k.startswith("observation."))
    if not keys:
        raise ValueError("Observation weights missing")
    for key in keys:
        tensor = state[key].detach().cpu().contiguous()
        digest.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
