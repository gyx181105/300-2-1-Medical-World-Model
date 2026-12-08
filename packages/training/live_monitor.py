"""Read-only Studio monitoring for terminal-launched training."""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "artifacts" / ".live-training"


def atomic_json(path, value):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class _Tee:
    """Mirror writes to the original stream and a log file."""

    def __init__(self, stream, file_obj):
        self._stream = stream
        self._file = file_obj

    def write(self, data):
        self._stream.write(data)
        try:
            self._file.write(data)
            self._file.flush()
        except OSError:
            pass
        return len(data)

    def flush(self):
        self._stream.flush()
        try:
            self._file.flush()
        except OSError:
            pass

    def isatty(self):
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def fileno(self):
        return self._stream.fileno()

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")


class LiveTraining:
    def __init__(self, stage):
        self.stage = stage
        self.record = None
        self._log_file = None
        self._stdout = None
        self._stderr = None

    def start(self, args):
        # Managed Studio jobs already have their own lifecycle and logs.
        if os.environ.get("MWM_MANAGED_JOB") == "1":
            return
        ROOT.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex
        out = Path(args.out).resolve()
        live_log = ROOT / (run_id + ".log")
        train_log = out / "train.log"
        out.mkdir(parents=True, exist_ok=True)
        self.record = {
            "id": run_id,
            "stage": self.stage,
            "out": str(out),
            "data": str(args.data),
            "epochs": args.epochs,
            "pid": os.getpid(),
            "started_at": time.time(),
            "status": "running",
            "architecture": (
                f"{args.encoder} + {args.decoder}"
                if self.stage == "observation"
                else str(args.dynamics)
            ),
            "log": str(live_log),
            "train_log": str(train_log),
        }
        self.write()
        self._attach_log(live_log, train_log)

    def _attach_log(self, live_log: Path, train_log: Path) -> None:
        # Append so restarts keep earlier fragments; tee keeps terminal output.
        live_log.parent.mkdir(parents=True, exist_ok=True)
        train_log.parent.mkdir(parents=True, exist_ok=True)
        # Write the same bytes to both files via a small fan-out wrapper.
        live_fh = live_log.open("a", encoding="utf-8", buffering=1)
        train_fh = train_log.open("a", encoding="utf-8", buffering=1)

        class _FanOut:
            def write(self, data, _files=(live_fh, train_fh)):
                for handle in _files:
                    try:
                        handle.write(data)
                        handle.flush()
                    except OSError:
                        pass
                return len(data)

            def flush(self, _files=(live_fh, train_fh)):
                for handle in _files:
                    try:
                        handle.flush()
                    except OSError:
                        pass

            def close(self, _files=(live_fh, train_fh)):
                for handle in _files:
                    try:
                        handle.close()
                    except OSError:
                        pass

        self._log_file = _FanOut()
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = _Tee(sys.__stdout__, self._log_file)
        sys.stderr = _Tee(sys.__stderr__, self._log_file)
        print(
            f"[live-training] logging to {live_log} and {train_log}",
            flush=True,
        )

    def write(self):
        if self.record:
            atomic_json(ROOT / (self.record["id"] + ".json"), self.record)

    def finish(self, status, error=None):
        if self.record:
            self.record.update(status=status, finished_at=time.time(), error=error)
            self.write()
        self._detach_log()

    def _detach_log(self):
        if self._stdout is not None:
            sys.stdout = self._stdout
            self._stdout = None
        if self._stderr is not None:
            sys.stderr = self._stderr
            self._stderr = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def monitored_main(main, monitor):
    try:
        main()
    except BaseException as exc:
        monitor.finish(
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            str(exc),
        )
        raise
    else:
        monitor.finish("completed")


def read_log_tail(path: Path, max_bytes: int = 65536) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        size = path.stat().st_size
        handle.seek(max(0, size - max_bytes))
        return handle.read(max_bytes).decode("utf-8", errors="replace")


def synthesize_history_log(history: list, stage: str = "") -> str:
    """Fallback text log for runs that started before stdout tee existed."""
    if not history:
        return ""
    lines = []
    for row in history:
        if not isinstance(row, dict):
            continue
        epoch = row.get("epoch")
        train = row.get("train_loss")
        val = row.get("val_loss")
        parts = [f"Epoch {epoch}"]
        if isinstance(train, (int, float)):
            parts.append(f"train {train:.6f}")
        if isinstance(val, (int, float)):
            parts.append(f"val {val:.6f}")
        if stage == "dynamics":
            latent = row.get("val_latent_loss")
            baseline = row.get("val_baseline_mse")
            if isinstance(latent, (int, float)):
                parts.append(f"latent {latent:.6f}")
            if isinstance(baseline, (int, float)):
                parts.append(f"base {baseline:.6f}")
        elif isinstance(row.get("val_baseline_mse"), (int, float)):
            parts.append(f"base {row['val_baseline_mse']:.6f}")
        if row.get("best"):
            parts.append("best")
        lines.append(" | ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")
