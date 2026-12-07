from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from apps.back.routes import state_evolution as route


class FakePatient:
    def __init__(self, value):
        self.value = value

    def model_dump(self, mode):
        return {"trajectory": self.value}


def fake_service(value=1):
    return SimpleNamespace(
        patients={"P": FakePatient(value)},
        replay=lambda *args: {
            "history": [], "actual": [{"day": 30, "features": {"AFP": 1}}],
            "persistence": [], "algorithm": {"type": "mlp"},
            "points": [], "metrics": {},
        },
    )


def request(ids):
    return route.CompareRequest(run_ids=ids, patient_id="P", start_index=0)


def test_compare_matched(monkeypatch):
    monkeypatch.setattr(route, "service", lambda _: fake_service())
    result = route.compare(request(["a", "b"]))
    assert [r["run_id"] for r in result["runs"]] == ["a", "b"]
    assert result["actual"][0]["day"] == 30


def test_compare_mismatch(monkeypatch):
    monkeypatch.setattr(route, "service", lambda run: fake_service(run))
    with pytest.raises(HTTPException) as exc:
        route.compare(request(["a", "b"]))
    assert exc.value.status_code == 422


def test_compare_duplicate():
    with pytest.raises(HTTPException) as exc:
        route.compare(request(["a", "a"]))
    assert exc.value.status_code == 422


def test_compare_missing_patient(monkeypatch):
    monkeypatch.setattr(route, "service", lambda _: SimpleNamespace(patients={}))
    with pytest.raises(HTTPException) as exc:
        route.compare(request(["a", "b"]))
    assert exc.value.status_code == 422
