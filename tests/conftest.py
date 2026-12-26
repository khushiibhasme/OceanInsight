"""Test fixtures: isolated SQLite DB + temp storage, synthetic images, API client."""
from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="oceaninsight_test_"))
_TMP_DATA = _TMP / "data"
_TMP_DATA.mkdir(parents=True, exist_ok=True)
if (ROOT / "data" / "assessment_rules.json").exists():
    shutil.copy2(ROOT / "data" / "assessment_rules.json", _TMP_DATA / "assessment_rules.json")

os.environ.update({
    # Default: a throw-away SQLite file. To run the same suite on MySQL / MariaDB,
    # point OI_TEST_DATABASE_URL at an EMPTY scratch database, e.g.
    #   mysql+pymysql://user:password@127.0.0.1:3306/oi_test?charset=utf8mb4
    "OI_DATABASE_URL": os.environ.get("OI_TEST_DATABASE_URL") or f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "OI_UPLOAD_DIR": str(_TMP / "uploads"),
    "OI_REPORT_DIR": str(_TMP / "reports"),
    "OI_DATA_DIR": str(_TMP_DATA),
    "OI_MODELS_DIR": str(_TMP / "models"),          # empty -> classical engine
    "OI_DEMO_CLASSIFIER": "morphology",
    "OI_LOG_LEVEL": "warning",
    "OI_COOKIE_SECURE": "false",
    "OI_AUTH_RATE_LIMIT_LOGIN_PER_MIN": "100",
    "OI_AUTH_RATE_LIMIT_REGISTER_PER_MIN": "100",
})

from fastapi.testclient import TestClient  # noqa: E402

from backend.auth import CSRF_HEADER  # noqa: E402
from backend.database import SessionLocal  # noqa: E402
from backend.main import app  # noqa: E402
from backend.models import User  # noqa: E402
from data.synthetic import make_frame  # noqa: E402


class CSRFAwareClient(TestClient):
    """TestClient that mirrors browser behavior by echoing ``oi_csrf`` on mutations."""

    def request(self, method, url, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        if method.upper() in ("POST", "PUT", "PATCH", "DELETE") and CSRF_HEADER not in headers:
            csrf = self.cookies.get("oi_csrf")
            if csrf:
                headers[CSRF_HEADER] = csrf
        return super().request(method, url, headers=headers, **kwargs)


def register_and_login(tc: CSRFAwareClient, username: str, email: str, password: str = "StrongPass123!",
                       full_name: str | None = None, role: str = "researcher") -> dict:
    r = tc.post("/api/auth/register", json={
        "username": username,
        "email": email,
        "full_name": full_name or username.title(),
        "password": password,
    })
    assert r.status_code == 201, r.text
    if role != "researcher":
        with SessionLocal() as db:
            u = db.query(User).filter(User.username == username.lower()).first()
            assert u is not None
            u.role = role
            db.commit()
    return r.json()


@pytest.fixture(scope="session")
def client():
    with CSRFAwareClient(app) as c:  # triggers lifespan (init_db, dirs, model load)
        # Promote default suite test account so existing tests cover admin/expert paths too.
        register_and_login(c, "suite_admin", "suite_admin@example.test", full_name="Suite Admin", role="admin")
        yield c


@pytest.fixture()
def anon_client():
    with CSRFAwareClient(app) as c:
        yield c


@pytest.fixture()
def user_client_factory():
    created: list[CSRFAwareClient] = []

    def _make(username: str, email: str | None = None, password: str = "StrongPass123!",
              full_name: str | None = None, role: str = "researcher") -> tuple[CSRFAwareClient, dict]:
        tc = CSRFAwareClient(app)
        tc.__enter__()
        created.append(tc)
        body = register_and_login(tc, username, email or f"{username}@example.test", password, full_name, role)
        return tc, body

    yield _make
    for tc in created:
        tc.__exit__(None, None, None)


def encode(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def synthetic_png() -> bytes:
    return encode(make_frame(width=900, height=700, seed=11, n_objects=14))


@pytest.fixture(scope="session")
def synthetic_png_2() -> bytes:
    return encode(make_frame(width=900, height=700, seed=23, n_objects=12))


def upload(client, data: bytes, filename: str = "frame.png", **fields):
    files = {"file": (filename, io.BytesIO(data), "image/png")}
    r = client.post("/api/analysis/upload", files=files, data={k: str(v) for k, v in fields.items()})
    return r


def wait_completed(client, sample_id: str) -> dict:
    # TestClient runs BackgroundTasks synchronously after the response, so the sample is done already
    r = client.get(f"/api/analysis/{sample_id}/progress")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "completed", body
    return body["result"]
