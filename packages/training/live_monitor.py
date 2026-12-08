"""Read-only Studio monitoring for terminal-launched training."""
import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "artifacts" / ".live-training"


def atomic_json(path, value):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class LiveTraining:
    def __init__(self, stage):
        self.stage = stage
        self.record = None

    def start(self, args):
        # Managed Studio jobs already have their own lifecycle and logs.
        if os.environ.get("MWM_MANAGED_JOB") == "1":
            return
        ROOT.mkdir(parents=True, exist_ok=True)
        self.record = {
            "id": uuid.uuid4().hex, "stage": self.stage,
            "out": str(args.out.resolve()), "data": str(args.data),
            "epochs": args.epochs, "pid": os.getpid(),
            "started_at": time.time(), "status": "running",
            "architecture": (f"{args.encoder} + {args.decoder}" if self.stage == "observation"
                             else str(args.dynamics)),
        }
        self.write()

    def write(self):
        if self.record:
            atomic_json(ROOT / (self.record["id"] + ".json"), self.record)

    def finish(self, status, error=None):
        if self.record:
            self.record.update(status=status, finished_at=time.time(), error=error)
            self.write()


def monitored_main(main, monitor):
    try:
        main()
    except BaseException as exc:
        monitor.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
        raise
    else:
        monitor.finish("completed")
