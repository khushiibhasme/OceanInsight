"""Comprehensive authentication, CSRF, rate-limit, demo, and user-data isolation tests.

Runs strictly against temporary SQLite DB and synthetic images from tests/conftest.py.
Never touches the repository's real database or uploads directory.
"""
from __future__ import annotations

import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.auth import CSRF_HEADER, hash_token, rate_limiter
from backend.config import get_settings
from backend.database import SessionLocal
from backend.main import app
from backend.models import AuthSession, Sample, User, utcnow
from data.synthetic import make_frame
from tests.conftest import encode, upload, wait_completed


def _uniq(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------ auth flow
def test_register_login_me_logout_lifecycle(anon_client):
    uname = _uniq("alice")
    email = f"{uname}@example.test"

    # Unauthenticated /api/auth/me returns 401
    assert anon_client.get("/api/auth/me").status_code == 401

    # Register creates HttpOnly session cookie + readable CSRF cookie + hashes password with Argon2id
    r = anon_client.post("/api/auth/register", json={
        "username": uname, "email": email, "full_name": "Alice Marine", "password": "VeryStrongPassword1!",
    })
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["user"]["username"] == uname
    assert body["user"]["role"] == "researcher"
    assert "password_hash" not in body["user"]
    assert "oi_session" in anon_client.cookies
    assert "oi_csrf" in anon_client.cookies
    set_cookies = [h.lower() for h in r.headers.get_list("set-cookie")]
    sess_header = next(h for h in set_cookies if h.startswith("oi_session="))
    assert "httponly" in sess_header
    assert "samesite=lax" in sess_header

    with SessionLocal() as db:
        u = db.query(User).filter(User.username == uname).first()
        assert u is not None and u.password_hash.startswith("$argon2id$")
        # Session token stored ONLY as SHA-256 hash, never raw
        raw_tok = anon_client.cookies.get("oi_session")
        s = db.query(AuthSession).filter(AuthSession.user_id == u.id).first()
        assert s is not None and s.token_hash == hash_token(raw_tok) and s.token_hash != raw_tok

    # /api/auth/me works
    me = anon_client.get("/api/auth/me")
    assert me.status_code == 200 and me.json()["user"]["email"] == email

    # Duplicate username or email rejected
    dup_u = anon_client.post("/api/auth/register", json={
        "username": uname, "email": f"other_{uname}@example.test", "full_name": "Dup", "password": "VeryStrongPassword1!",
    })
    assert dup_u.status_code == 409
    dup_e = anon_client.post("/api/auth/register", json={
        "username": _uniq("bob"), "email": email.upper(), "full_name": "Dup", "password": "VeryStrongPassword1!",
    })
    assert dup_e.status_code == 409

    # Logout revokes session server-side
    out = anon_client.post("/api/auth/logout")
    assert out.status_code == 200
    assert anon_client.get("/api/auth/me").status_code == 401

    # Failed login returns generic error without disclosing account existence
    bad_pw = anon_client.post("/api/auth/login", json={"identifier": uname, "password": "WrongPassword123"})
    bad_user = anon_client.post("/api/auth/login", json={"identifier": "nonexistent_xyz", "password": "WrongPassword123"})
    assert bad_pw.status_code == 401 and bad_user.status_code == 401
    assert bad_pw.json()["error"]["message"] == bad_user.json()["error"]["message"]

    # Login by email succeeds
    ok = anon_client.post("/api/auth/login", json={"identifier": email, "password": "VeryStrongPassword1!"})
    assert ok.status_code == 200 and ok.json()["user"]["username"] == uname


def test_legacy_and_reserved_accounts_cannot_be_claimed_or_logged_into(anon_client):
    # Legacy seeded researcher has password_hash=NULL
    with SessionLocal() as db:
        legacy = db.query(User).filter(User.username == "researcher").first()
        assert legacy is not None and legacy.password_hash is None

    # Cannot register reserved usernames
    for name in ("researcher", "admin", "demo", "root", "system"):
        r = anon_client.post("/api/auth/register", json={
            "username": name, "email": f"{name}_{uuid.uuid4().hex[:5]}@example.test",
            "full_name": "Attacker", "password": "StrongPassword123!",
        })
        assert r.status_code == 409, (name, r.text)

    # Cannot log into legacy passwordless user
    r2 = anon_client.post("/api/auth/login", json={"identifier": "researcher", "password": "anything-at-all"})
    assert r2.status_code == 401


def test_expired_session_rejected(anon_client):
    uname = _uniq("exp")
    r = anon_client.post("/api/auth/register", json={
        "username": uname, "email": f"{uname}@example.test", "full_name": "Expired User", "password": "StrongPassword123!",
    })
    assert r.status_code == 201
    with SessionLocal() as db:
        u = db.query(User).filter(User.username == uname).first()
        sess = db.query(AuthSession).filter(AuthSession.user_id == u.id).first()
        sess.expires_at = utcnow() - dt.timedelta(seconds=5)
        db.commit()
    me = anon_client.get("/api/auth/me")
    assert me.status_code == 401 and me.json()["error"]["code"] == "session_expired"


def test_csrf_protection_blocks_mutation_without_token():
    with TestClient(app) as raw_client:  # NOT CSRFAwareClient
        uname = _uniq("csrf")
        r = raw_client.post("/api/auth/register", json={
            "username": uname, "email": f"{uname}@example.test", "full_name": "CSRF User", "password": "StrongPassword123!",
        })
        assert r.status_code == 201
        csrf = r.json()["csrf_token"]

        # Without X-CSRF-Token header -> 403
        blocked = raw_client.patch("/api/auth/me", json={"full_name": "Hacked"})
        assert blocked.status_code == 403 and blocked.json()["error"]["code"] == "csrf_missing"

        # With wrong X-CSRF-Token header -> 403
        wrong = raw_client.patch("/api/auth/me", json={"full_name": "Hacked"}, headers={CSRF_HEADER: "wrong"})
        assert wrong.status_code == 403

        # With matching X-CSRF-Token header -> 200
        ok = raw_client.patch("/api/auth/me", json={"full_name": "Valid Update"}, headers={CSRF_HEADER: csrf})
        assert ok.status_code == 200 and ok.json()["user"]["full_name"] == "Valid Update"


def test_cross_origin_mutation_rejected(anon_client):
    r = anon_client.post(
        "/api/auth/login",
        json={"identifier": "nobody", "password": "password12345"},
        headers={"Origin": "https://evil.example"},
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_origin_mismatch"


def test_login_rate_limiting(anon_client, monkeypatch):
    monkeypatch.setenv("OI_AUTH_RATE_LIMIT_LOGIN_PER_MIN", "3")
    get_settings.cache_clear()
    rate_limiter.reset()
    try:
        codes = [
            anon_client.post("/api/auth/login", json={"identifier": "nobody", "password": "bad"}).status_code
            for _ in range(4)
        ]
        assert codes[:3] == [401, 401, 401]
        assert codes[3] == 429
    finally:
        monkeypatch.setenv("OI_AUTH_RATE_LIMIT_LOGIN_PER_MIN", "100")
        get_settings.cache_clear()
        rate_limiter.reset()


# ------------------------------------------------------- unauthenticated access
def test_unauthenticated_access_blocked_everywhere(anon_client):
    for path in (
        "/api/samples",
        "/api/samples/OI-20261227-AAAA",
        "/api/gallery",
        "/api/unknowns",
        "/api/locations",
        "/api/analytics/overview",
        "/api/analytics/distribution",
        "/api/analytics/timeseries",
        "/api/analytics/confidence",
        "/api/analytics/recurring-unknowns",
        "/api/analytics/alerts",
        "/api/analytics/what-changed",
        "/api/discovery/map",
        "/api/discovery/clusters",
        "/api/reviews/queue",
        "/api/reviews",
        "/api/reviews/export",
        "/api/reports",
        "/api/system/settings",
        "/api/media/originals/anything.png",
    ):
        r = anon_client.get(path)
        assert r.status_code == 401, (path, r.status_code, r.text)

    # Unrestricted /uploads mount is completely gone
    assert anon_client.get("/uploads/originals/anything.png").status_code == 404

    # Public status endpoint does not leak real users' counts or settings
    st = anon_client.get("/api/system/status")
    assert st.status_code == 200
    assert st.json()["counts"] is None and st.json()["settings"] is None and st.json()["scope"] == "public"

    # Public health endpoint works for Render health checks
    health = anon_client.get("/api/system/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"


# ---------------------------------------------------------- multi-user isolation
def test_user_a_cannot_access_user_b_data_or_leak_through_ai(user_client_factory, anon_client):
    ua_name, ub_name = _uniq("user_a"), _uniq("user_b")
    client_a, body_a = user_client_factory(ua_name, full_name="Alice Scientist")
    client_b, body_b = user_client_factory(ub_name, full_name="Bob Scientist")

    img_bytes = encode(make_frame(width=900, height=700, seed=101, n_objects=12))

    # User B uploads a sample trying to spoof analyst="Alice Scientist"
    up_b = upload(client_b, img_bytes, filename="b_frame.png", location="Bob Private Cove",
                  analyst="Alice Scientist", threshold=0.99, batch_id="BOBBATCH1")
    assert up_b.status_code == 202, up_b.text
    sid_b = up_b.json()["sample_id"]
    detail_b = wait_completed(client_b, sid_b)

    # Ownership ALWAYS belongs to authenticated User B, never spoofed analyst field
    assert detail_b["analyst"] == "Bob Scientist"
    with SessionLocal() as db:
        sb = db.query(Sample).filter(Sample.sample_id == sid_b).first()
        assert sb.created_by_id == body_b["user"]["id"]

    # User B generates a PDF report and submits a review
    rep_b = client_b.post(f"/api/reports/{sid_b}")
    assert rep_b.status_code == 201, rep_b.text
    rid_b = rep_b.json()["report_id"]

    det_b_id = detail_b["detections"][0]["id"]
    unk_b_id = detail_b["unknown_observations"][0]["id"]
    rev_b = client_b.post("/api/reviews", json={
        "detection_id": det_b_id, "action": "confirm", "label": "Diatom", "reviewer": "Fake Impersonator",
    })
    assert rev_b.status_code == 201
    # Reviewer name is forced to authenticated user, NEVER spoofed
    assert rev_b.json()["review"]["reviewer"] == "Bob Scientist"

    # Regular researcher CANNOT claim expert role
    exp_try = client_b.post("/api/reviews", json={
        "detection_id": det_b_id, "action": "confirm", "label": "Diatom", "reviewer_role": "expert",
    })
    assert exp_try.status_code == 403 and exp_try.json()["error"]["code"] == "role_not_allowed"

    # Regular researcher CANNOT change global settings or reload model
    assert client_b.put("/api/system/settings", json={"confidence_threshold": 0.9}).status_code == 403
    assert client_b.post("/api/system/model/reload").status_code == 403

    # User A cannot see, modify, delete, or download ANY of User B's resources — even knowing exact IDs/URLs
    assert client_a.get(f"/api/samples/{sid_b}").status_code == 404
    assert client_a.get(f"/api/analysis/{sid_b}/progress").status_code == 404
    assert client_a.get("/api/analysis/batch/BOBBATCH1").status_code == 404
    assert client_a.get(f"/api/samples/{sid_b}/detections").status_code == 404
    assert client_a.delete(f"/api/samples/{sid_b}").status_code == 404
    assert client_a.get(f"/api/unknowns/{unk_b_id}").status_code == 404
    assert client_a.get(f"/api/discovery/observation/{det_b_id}").status_code == 404
    assert client_a.post("/api/reviews", json={"detection_id": det_b_id, "action": "reject"}).status_code == 404
    assert client_a.get(f"/api/reports/{rid_b}").status_code == 404
    assert client_a.get(f"/api/reports/{rid_b}/download").status_code == 404
    assert client_a.get(f"/api/reports/{rid_b}/view").status_code == 404
    assert client_a.delete(f"/api/reports/{rid_b}").status_code == 404
    assert client_a.post(f"/api/reports/{sid_b}").status_code == 404

    # Protected media URLs: owner gets 200, User A gets 404, unauthenticated gets 401
    for url in (
        detail_b["images"]["original_url"],
        detail_b["images"]["analyzed_url"],
        detail_b["detections"][0]["crop_url"],
    ):
        assert url.startswith("/api/media/")
        assert client_b.get(url).status_code == 200
        assert client_a.get(url).status_code == 404
        assert anon_client.get(url).status_code == 401

    # Path traversal blocked
    assert client_b.get("/api/media/originals/../../backend/config.py").status_code in (400, 404)

    # Aggregate endpoints return EMPTY / ZERO for User A
    assert client_a.get("/api/samples").json()["total"] == 0
    assert client_a.get("/api/gallery").json()["items"] == []
    assert client_a.get("/api/unknowns").json()["items"] == []
    assert client_a.get("/api/locations").json()["items"] == []
    assert client_a.get("/api/reports").json()["items"] == []
    assert client_a.get("/api/reviews").json()["items"] == []
    assert client_a.get("/api/reviews/queue").json()["total"] == 0
    assert client_a.get("/api/reviews/export?fmt=json").json()["count"] == 0
    assert client_a.get("/api/analytics/overview").json()["samples"] == 0
    assert client_a.get("/api/analytics/distribution").json()["total"] == 0
    assert client_a.get("/api/discovery/map").json()["n"] == 0
    assert "Bob Private Cove" not in str(client_a.get("/api/analytics/overview").json())

    # User A uploads the EXACT SAME IMAGE bytes: must NOT reveal User B's duplicate_of, matches, or verified reference!
    up_a = upload(client_a, img_bytes, filename="a_same.png", location="Alice Bay", threshold=0.99)
    assert up_a.status_code == 202
    detail_a = wait_completed(client_a, up_a.json()["sample_id"])
    assert detail_a["duplicate_of"] is None
    assert all(u["match_count"] == 0 for u in detail_a["unknown_observations"])
    assert all(d["knowledge"]["signals"]["reference_count"] == 0 for d in detail_a["detections"])


# ----------------------------------------------------------- read-only demo
def test_portfolio_demo_is_public_read_only_and_isolated(anon_client):
    ov = anon_client.get("/api/demo/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert body["demo"] is True and body["read_only"] is True and body["samples"] >= 1
    assert body["model"]["metrics"] is None  # empty models dir -> never fabricated

    lst = anon_client.get("/api/demo/samples")
    assert lst.status_code == 200 and lst.json()["items"]
    demo_id = lst.json()["items"][0]["sample_id"]
    assert demo_id.startswith("DEMO-")

    detail = anon_client.get(f"/api/demo/samples/{demo_id}")
    assert detail.status_code == 200 and detail.json()["read_only"] is True
    assert anon_client.get(detail.json()["images"]["original_url"]).status_code == 200
    assert anon_client.get(detail.json()["images"]["analyzed_url"]).status_code == 200

    # Demo has no mutation methods
    assert anon_client.post("/api/demo/samples").status_code == 405
    assert anon_client.delete(f"/api/demo/samples/{demo_id}").status_code == 405

    # Demo endpoints cannot reach traversal or real files
    assert anon_client.get("/api/demo/media/DEMO-001/../../config.py").status_code == 404
    assert anon_client.get("/api/demo/samples/OI-20261227-AAAA").status_code == 404


def test_registration_can_be_disabled_for_ephemeral_deployments(anon_client, monkeypatch):
    monkeypatch.setenv("OI_ALLOW_REGISTRATION", "false")
    get_settings.cache_clear()
    try:
        r = anon_client.post("/api/auth/register", json={
            "username": _uniq("blocked"), "email": f"{_uniq('b')}@example.test",
            "full_name": "Blocked User", "password": "StrongPassword123!",
        })
        assert r.status_code == 403 and r.json()["error"]["code"] == "registration_disabled"
    finally:
        monkeypatch.setenv("OI_ALLOW_REGISTRATION", "true")
        get_settings.cache_clear()


def test_admin_can_update_settings_and_reload_model(client):
    r = client.put("/api/system/settings", json={"confidence_threshold": 0.55})
    assert r.status_code == 200 and r.json()["confidence_threshold"] == 0.55
    rel = client.post("/api/system/model/reload")
    assert rel.status_code == 200
    client.put("/api/system/settings", json={"confidence_threshold": 0.50})


def test_image_pixel_limit_enforced(client, monkeypatch):
    monkeypatch.setenv("OI_MAX_IMAGE_PIXELS", "10000")
    get_settings.cache_clear()
    try:
        big_enough = encode(make_frame(width=200, height=200, seed=3, n_objects=2))  # 40,000 px > 10,000
        r = upload(client, big_enough, filename="too_many_px.png")
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad_dimensions"
    finally:
        monkeypatch.setenv("OI_MAX_IMAGE_PIXELS", "40000000")
        get_settings.cache_clear()


def test_sample_quota_enforced(user_client_factory, monkeypatch):
    tc, _ = user_client_factory(_uniq("quota"))
    monkeypatch.setenv("OI_MAX_SAMPLES_PER_USER", "1")
    get_settings.cache_clear()
    try:
        img = encode(make_frame(width=300, height=240, seed=5, n_objects=4))
        r1 = upload(tc, img, filename="one.png")
        assert r1.status_code == 202
        wait_completed(tc, r1.json()["sample_id"])
        r2 = upload(tc, img, filename="two.png")
        assert r2.status_code == 429 and r2.json()["error"]["code"] == "sample_quota_exceeded"
    finally:
        monkeypatch.setenv("OI_MAX_SAMPLES_PER_USER", "0")
        get_settings.cache_clear()
