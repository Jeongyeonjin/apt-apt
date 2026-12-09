"""FastAPI 엔드포인트: 경로·상태 코드만 확인 (값 계산은 test_pipeline의 service 테스트)."""
import os
import sys
import tempfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
os.environ.setdefault("APT_DB_URL", f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'api.db')}")
import main  # noqa: E402

client = TestClient(main.app)


def test_policies_endpoint():
    r = client.get("/policies")
    assert r.status_code == 200
    assert {p["id"] for p in r.json()} >= {"loan_2019_12", "lhz_2025_10"}


def test_percentiles_endpoint_errors(monkeypatch):
    from apt_pipeline.db import Database
    monkeypatch.setattr(main, "db", Database(f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'e.db')}"))
    assert client.get("/percentiles/서울/2010").status_code == 404
    assert client.get("/percentiles/서울/2025-13").status_code == 422
    assert client.get("/percentiles/서울/2025-01?p=150").status_code == 422
    assert client.get("/percentiles/없는구/2025").status_code == 422


def test_policy_window_endpoint_errors(monkeypatch):
    from apt_pipeline.db import Database
    monkeypatch.setattr(main, "db", Database(f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'w.db')}"))
    assert client.get("/policy_window/없는정책").status_code == 404
    assert client.get("/policy_window/loan_2025_06?months=3").status_code == 422
