"""Content fingerprints for evaluation provenance, not retroactive training proof."""
import hashlib
import json
from pathlib import Path

_DATASET_HASH_CACHE: dict[tuple, str] = {}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _files_stat_fingerprint(files, root):
    """Cheap invalidation key from path + mtime + size (not file contents)."""
    return tuple(
        (p.relative_to(root).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
        for p in files
    )


def dataset_sha256(root, patient_ids=None):
    """Hash dataset JSON files.

    Repeated calls in the same process (train start / mid / end checks) reuse an
    in-memory cache keyed by directory identity + per-JSON path/mtime/size.
    A sidecar ``.dataset_sha256`` is also written so subsequent runs skip full
    content hashing when those file stats are unchanged.

    When ``patient_ids`` is provided (e.g. ``--max-patients``), only those
    patient files are hashed — faster for smoke runs and matches the subset
    actually used for training.
    """
    root = Path(root).resolve()
    if root.suffix == ".pt":
        return file_sha256(root)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Dataset manifest or JSON files missing")

    subset_key = (
        tuple(sorted(patient_ids))
        if patient_ids is not None
        else None
    )

    if subset_key is None:
        files = sorted(root.rglob("*.json"))
        if not files:
            raise ValueError("Dataset manifest or JSON files missing")
        if any(p.is_symlink() for p in files):
            raise ValueError("Symlinked dataset files are unsupported")

        files_fp = _files_stat_fingerprint(files, root)
        cache_key = (str(root), files_fp, None)
        cached = _DATASET_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached

        files_fp_hash = json_sha256([list(item) for item in files_fp])
        sidecar = root / ".dataset_sha256"
        if sidecar.is_file():
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8"))
                if (
                    payload.get("files_stat_sha256") == files_fp_hash
                    and isinstance(payload.get("sha256"), str)
                    and len(payload["sha256"]) == 64
                ):
                    _DATASET_HASH_CACHE[cache_key] = payload["sha256"]
                    return payload["sha256"]
            except (OSError, ValueError, TypeError, KeyError):
                pass

        digest = json_sha256(
            [
                (p.relative_to(root).as_posix(), file_sha256(p))
                for p in files
            ]
        )
        _DATASET_HASH_CACHE[cache_key] = digest
        try:
            tmp = sidecar.with_suffix(".sha256.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "sha256": digest,
                        "files_stat_sha256": files_fp_hash,
                        "n_json": len(files),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(sidecar)
        except OSError:
            pass
        return digest

    files = []
    for patient_id in subset_key:
        if Path(patient_id).name != patient_id:
            raise ValueError("非法患者 ID")
        path = root / f"{patient_id}.json"
        if not path.is_file():
            raise ValueError(f"患者文件缺失: {path}")
        if path.is_symlink():
            raise ValueError("Symlinked dataset files are unsupported")
        files.append(path)

    files_fp = _files_stat_fingerprint(files, root)
    cache_key = (str(root), files_fp, subset_key)
    cached = _DATASET_HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    digest = json_sha256(
        [
            ("subset", len(files)),
            *[
                (p.relative_to(root).as_posix(), file_sha256(p))
                for p in files
            ],
        ]
    )
    _DATASET_HASH_CACHE[cache_key] = digest
    return digest


def observation_sha256(state):
    """Hash the frozen observation tensors embedded in the actual dynamics checkpoint."""
    digest = hashlib.sha256()
    keys = sorted(k for k in state if k.startswith("observation."))
    if not keys:
        raise ValueError("Observation weights missing")
    for key in keys:
        tensor = state[key].detach().cpu().contiguous()
        digest.update(
            json.dumps(
                [key, str(tensor.dtype), list(tensor.shape)]
            ).encode()
        )
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
