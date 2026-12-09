import json
from fastapi.testclient import TestClient
from apps.back.studio import app
from apps.back.routes import algorithm_jobs as jobs


def test_job_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "ROOT", tmp_path / ".algorithm-jobs")
    monkeypatch.setattr(jobs, "PROCESSES", {})
    (tmp_path / "msp-v01").mkdir()
    obs = tmp_path / "mwm-o-v01"
    obs.mkdir()
    (obs / "best.pt").write_bytes(b"test checkpoint")

    class Process:
        returncode = None
        def poll(self):
            return self.returncode
        def terminate(self):
            self.returncode = -15

    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **kw: Process())
    client = TestClient(app)
    base = "/api/v1/algorithm-jobs"
    assert client.post(base, json={"data": "../escape"}).status_code == 400
    assert client.post(base, json={"epochs": 0}).status_code == 422
    job = client.post(base, json={"epochs": 2}).json()
    jid = job["id"]
    assert client.post(f"{base}/{jid}/start").status_code == 200
    other = client.post(base, json={}).json()["id"]
    assert client.post(f"{base}/{other}/start").status_code == 409
    out = tmp_path / jid
    out.mkdir()
    (out / "history.json").write_text(json.dumps([{"epoch": 1}]))
    assert client.get(f"{base}/{jid}/log").json()["job"]["epoch"] == 1
    assert client.post(f"{base}/{jid}/stop").status_code == 200
    assert client.get(f"{base}/{jid}/log").json()["job"]["status"] == "stopped"
    assert client.post(f"{base}/{jid}/start").status_code == 409
    assert client.delete(f"{base}/{jid}").status_code == 200
    assert not (tmp_path / ".algorithm-jobs" / (jid + ".json")).exists()
    assert not out.exists()
    assert client.get(f"{base}/{jid}/log").status_code == 404
    created = client.post(base, json={}).json()["id"]
    assert client.delete(f"{base}/{created}").status_code == 200


def test_source_prefers_compiled_pt_over_raw_dir(tmp_path, monkeypatch):
    """Same stem: datasets/*.pt must win over artifacts/{name}/ cohort dir."""
    monkeypatch.setattr(jobs, "ARTIFACTS_DIR", tmp_path)
    raw = tmp_path / "msp-v-10000"
    raw.mkdir()
    (raw / "manifest.json").write_text("{}")
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    pt = datasets / "msp-v-10000.pt"
    pt.write_bytes(b"tensor-dataset")
    resolved = jobs.source("msp-v-10000")
    assert resolved == pt.resolve()
    assert resolved.is_file()


def test_benchmark_sources_lists_pt_before_raw_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ARTIFACTS_DIR", tmp_path)
    raw = tmp_path / "msp-v-10000"
    raw.mkdir()
    (raw / "manifest.json").write_text("{}")
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "msp-v-10000.pt").write_bytes(b"tensor-dataset")
    names = jobs.benchmark_sources()["datasets"]
    assert names[0] == "msp-v-10000"
    assert names.count("msp-v-10000") == 1


def test_result_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ARTIFACTS_DIR", tmp_path)
    obs = tmp_path / "mwm-o-v01"
    obs.mkdir()
    checkpoint = obs / "best.pt"
    checkpoint.write_bytes(b"source")
    c = jobs.JobConfig().model_dump()
    job = {"id": "run", "config": c, "source_sha256": jobs.fingerprint(checkpoint)}
    out = tmp_path / "run"
    out.mkdir()
    algorithm = {"type": "mlp"}
    (out / "config.json").write_text(json.dumps({**c, "algorithm": algorithm}))
    (out / "evaluation.json").write_text(json.dumps({"algorithm": algorithm}))
    (out / "best.pt").touch()
    assert jobs.verify_result(job)
    checkpoint.write_bytes(b"changed")
    assert not jobs.verify_result(job)
