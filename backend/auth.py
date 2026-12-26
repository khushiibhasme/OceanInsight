"""Authentication, sessions, CSRF protection, rate limiting and ownership checks.

Design:
* Passwords hashed with Argon2id (OWASP baseline parameters sized for 512 MB hosts).
* Random 256-bit session tokens stored in ``auth_sessions`` only as SHA-256 hashes.
* Separate random CSRF token bound to each session (hash stored in DB, raw value
  sent in a readable SameSite cookie and required via ``X-CSRF-Token`` on mutations).
* ``HttpOnly``, ``SameSite``, and production-``Secure`` session cookies.
* Legacy/seeded users (``password_hash IS NULL``) can never log in and reserved
  usernames can never be claimed by self-registration.
* In-memory sliding-window rate limiter per client IP / identifier (single-worker
  friendly; reset on restart — see docs/DEPLOYMENT.md for multi-worker setups).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import logging
import re
import secrets
import sys
import threading
import time
from collections import deque
from typing import Annotated
from urllib.parse import urlparse

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import AuthSession, Sample, User, utcnow

log = logging.getLogger("oceaninsight.auth")

router = APIRouter(prefix="/api/auth", tags=["auth"])

# OWASP minimum recommended Argon2id baseline (19 MiB RAM, 2 iterations, 1 lane).
# Strong against GPU cracking while staying safe on 512 MB hosts such as Render Free.
_hasher = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
_DUMMY_HASH = _hasher.hash("__oceaninsight_dummy_password__")

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,39}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

RESERVED_USERNAMES = frozenset({
    "researcher",
    "admin",
    "administrator",
    "system",
    "demo",
    "__demo__",
    "root",
    "guest",
    "anonymous",
    "owner",
    "support",
    "oceaninsight",
    "moderator",
    "expert",
    "api",
    "static",
    "uploads",
    "reports",
})

CSRF_HEADER = "X-CSRF-Token"


# ----------------------------------------------------------------- rate limiter
class _SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter with bounded cleanup."""

    def __init__(self, window_seconds: float = 60.0, max_keys: int = 10_000):
        self.window = window_seconds
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}
        self._last_prune = time.monotonic()

    def _prune(self, now: float) -> None:
        if now - self._last_prune < self.window and len(self._hits) < self.max_keys:
            return
        cutoff = now - self.window
        dead = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
        for k in dead:
            del self._hits[k]
        if len(self._hits) > self.max_keys:
            # Drop oldest entries if attacked with random keys
            for k in list(self._hits.keys())[: len(self._hits) - self.max_keys]:
                del self._hits[k]
        self._last_prune = now

    def check(self, key: str, limit: int) -> tuple[bool, int]:
        """Record an attempt. Returns (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            self._prune(now)
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry = max(1, int(self.window - (now - q[0])) + 1)
                return False, retry
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = _SlidingWindowLimiter(window_seconds=60.0)


def _client_ip(request: Request) -> str:
    settings = get_settings()
    if settings.trust_proxy_headers:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()[:64] or "unknown"
    return (request.client.host if request.client else "unknown")[:64]


def _enforce_rate_limit(request: Request, action: str, limit: int, extra_key: str | None = None) -> None:
    ip = _client_ip(request)
    ok, retry = rate_limiter.check(f"{action}:ip:{ip}", limit)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail={"code": "rate_limited", "message": "Too many attempts. Please wait a minute and try again."},
            headers={"Retry-After": str(retry)},
        )
    if extra_key:
        ok2, retry2 = rate_limiter.check(f"{action}:id:{extra_key}", max(limit, 10))
        if not ok2:
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limited", "message": "Too many attempts. Please wait a minute and try again."},
                headers={"Retry-After": str(retry2)},
            )


# --------------------------------------------------------------- hashing/tokens
def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    if not password_hash:
        # Spend comparable Argon2id time so missing/legacy accounts don't leak via timing.
        try:
            _hasher.verify(_DUMMY_HASH, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            pass
        return False
    try:
        return bool(_hasher.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def is_admin(user: User) -> bool:
    role = (user.role or "").strip().lower()
    if role == "admin":
        return True
    return (user.username or "").strip().lower() in get_settings().admin_username_set


def is_expert_reviewer(user: User) -> bool:
    role = (user.role or "").strip().lower()
    return role in ("expert", "admin") or is_admin(user)


def user_dict(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "full_name": user.full_name or user.username,
        "email": user.email,
        "role": "admin" if is_admin(user) else (user.role or "researcher"),
        "is_admin": is_admin(user),
        "can_expert_review": is_expert_reviewer(user),
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


def _display_name(user: User) -> str:
    return (user.full_name or user.username or "Researcher").strip()[:128]


# -------------------------------------------------------------- cookie helpers
def _set_auth_cookies(response: Response, raw_token: str, raw_csrf: str, ttl_seconds: int) -> None:
    s = get_settings()
    secure = s.effective_cookie_secure
    samesite = s.effective_cookie_samesite
    response.set_cookie(
        key=s.session_cookie_name,
        value=raw_token,
        max_age=ttl_seconds,
        path="/",
        secure=secure,
        httponly=True,
        samesite=samesite,
    )
    response.set_cookie(
        key=s.csrf_cookie_name,
        value=raw_csrf,
        max_age=ttl_seconds,
        path="/",
        secure=secure,
        httponly=False,  # JS reads this value to send in X-CSRF-Token header
        samesite=samesite,
    )


def _clear_auth_cookies(response: Response) -> None:
    s = get_settings()
    secure = s.effective_cookie_secure
    samesite = s.effective_cookie_samesite
    response.delete_cookie(key=s.session_cookie_name, path="/", secure=secure, httponly=True, samesite=samesite)
    response.delete_cookie(key=s.csrf_cookie_name, path="/", secure=secure, httponly=False, samesite=samesite)


def _create_session(db: Session, user: User, request: Request, response: Response) -> tuple[AuthSession, str]:
    s = get_settings()
    now = utcnow()
    ttl_seconds = max(300, int(s.session_ttl_hours) * 3600)
    raw_token = secrets.token_urlsafe(32)
    raw_csrf = secrets.token_urlsafe(32)
    ua = (request.headers.get("user-agent") or "")[:255] or None
    sess = AuthSession(
        user_id=user.id,
        token_hash=hash_token(raw_token),
        csrf_token_hash=hash_token(raw_csrf),
        expires_at=now + dt.timedelta(seconds=ttl_seconds),
        created_at=now,
        last_seen_at=now,
        revoked_at=None,
        user_agent=ua,
    )
    db.add(sess)
    # Opportunistic cleanup of expired/revoked sessions for this user
    db.query(AuthSession).filter(
        AuthSession.user_id == user.id,
        AuthSession.expires_at < now - dt.timedelta(days=1),
    ).delete(synchronize_session=False)
    db.commit()
    db.refresh(sess)
    _set_auth_cookies(response, raw_token, raw_csrf, ttl_seconds)
    return sess, raw_csrf


def _origin_matches(request: Request) -> bool:
    """Protect login/register endpoints against cross-site form CSRF when browsers send Origin/Referer."""
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return True  # non-browser clients (curl/httpx/TestClient) omit Origin/Referer
    try:
        parsed = urlparse(origin)
        source_origin = f"{parsed.scheme}://{parsed.netloc}".lower()
    except ValueError:
        return False
    req_host = (request.headers.get("host") or request.url.netloc or "").lower()
    allowed = {o.rstrip("/").lower() for o in get_settings().cors_origin_list}
    if req_host:
        allowed.add(f"http://{req_host}")
        allowed.add(f"https://{req_host}")
    return source_origin in allowed


def _check_origin_or_403(request: Request) -> None:
    if not _origin_matches(request):
        raise HTTPException(
            status_code=403,
            detail={"code": "csrf_origin_mismatch", "message": "Cross-site request rejected."},
        )


def _verify_csrf_for_session(request: Request, sess: AuthSession) -> None:
    s = get_settings()
    _check_origin_or_403(request)
    header_token = (request.headers.get(CSRF_HEADER) or "").strip()
    if not header_token or not sess.csrf_token_hash:
        raise HTTPException(
            status_code=403,
            detail={"code": "csrf_missing", "message": "Missing or invalid CSRF token."},
        )
    cookie_token = (request.cookies.get(s.csrf_cookie_name) or "").strip()
    if cookie_token and not hmac.compare_digest(cookie_token, header_token):
        raise HTTPException(
            status_code=403,
            detail={"code": "csrf_invalid", "message": "CSRF token mismatch."},
        )
    if not hmac.compare_digest(hash_token(header_token), sess.csrf_token_hash):
        raise HTTPException(
            status_code=403,
            detail={"code": "csrf_invalid", "message": "CSRF token is invalid."},
        )


# ----------------------------------------------------------- session lookup
def get_optional_auth(request: Request, db: Session) -> tuple[User, AuthSession] | None:
    """Return (user, session) if a valid, unexpired, unrevoked session cookie exists."""
    cookie_name = get_settings().session_cookie_name
    raw_token = request.cookies.get(cookie_name)
    if not raw_token:
        return None
    sess = db.query(AuthSession).filter(AuthSession.token_hash == hash_token(raw_token)).first()
    if not sess or sess.revoked_at is not None:
        return None
    now = utcnow()
    if sess.expires_at <= now:
        return None
    user = db.get(User, sess.user_id)
    if not user or user.is_active is False:
        return None
    if sess.last_seen_at is None or (now - sess.last_seen_at).total_seconds() >= 60:
        sess.last_seen_at = now
        db.commit()
    return user, sess


def _auth_failure_exc(request: Request, db: Session) -> HTTPException:
    raw_token = request.cookies.get(get_settings().session_cookie_name)
    if raw_token:
        sess = db.query(AuthSession).filter(AuthSession.token_hash == hash_token(raw_token)).first()
        if sess and (sess.revoked_at is not None or sess.expires_at <= utcnow()):
            return HTTPException(
                status_code=401,
                detail={"code": "session_expired", "message": "Your session has expired. Please sign in again."},
            )
    return HTTPException(
        status_code=401,
        detail={"code": "auth_required", "message": "Authentication is required. Please sign in."},
    )


# ----------------------------------------------------------- FastAPI deps
def require_auth(request: Request, db: Annotated[Session, Depends(get_db)]) -> tuple[User, AuthSession]:
    pair = get_optional_auth(request, db)
    if not pair:
        raise _auth_failure_exc(request, db)
    return pair


def require_user(auth: Annotated[tuple[User, AuthSession], Depends(require_auth)]) -> User:
    return auth[0]


def require_user_mutation(
    request: Request,
    auth: Annotated[tuple[User, AuthSession], Depends(require_auth)],
) -> User:
    user, sess = auth
    if request.method in _UNSAFE_METHODS:
        _verify_csrf_for_session(request, sess)
    return user


def require_admin(user: Annotated[User, Depends(require_user)]) -> User:
    if not is_admin(user):
        raise HTTPException(
            status_code=403,
            detail={"code": "admin_required", "message": "Administrator privileges are required for this action."},
        )
    return user


def require_admin_mutation(user: Annotated[User, Depends(require_user_mutation)]) -> User:
    if not is_admin(user):
        raise HTTPException(
            status_code=403,
            detail={"code": "admin_required", "message": "Administrator privileges are required for this action."},
        )
    return user


def optional_user(request: Request, db: Annotated[Session, Depends(get_db)]) -> User | None:
    pair = get_optional_auth(request, db)
    return pair[0] if pair else None


def require_owned_sample(db: Session, sample_id: str, user: User) -> Sample:
    """Fetch a sample owned strictly by ``user``; return 404 otherwise (no ID enumeration)."""
    s = db.query(Sample).filter(Sample.sample_id == sample_id, Sample.created_by_id == user.id).first()
    if not s:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Sample not found."})
    return s


# -------------------------------------------------------------- schemas
class RegisterIn(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=3, max_length=160)
    full_name: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=10, max_length=128)


class LoginIn(BaseModel):
    identifier: str | None = Field(None, max_length=160)
    username: str | None = Field(None, max_length=160)
    email: str | None = Field(None, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class ProfilePatch(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=128)


def _clean_text(value: str) -> str:
    return "".join(ch for ch in value if ch.isprintable()).strip()


def _validate_username(raw: str) -> str:
    username = (raw or "").strip().lower()
    if not _USERNAME_RE.match(username):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_username",
                "message": "Username must be 3-40 characters using lowercase letters, digits, '.', '_' or '-'.",
            },
        )
    if username in RESERVED_USERNAMES:
        raise HTTPException(
            status_code=409,
            detail={"code": "username_reserved", "message": "That username is reserved and cannot be registered."},
        )
    return username


def _validate_email(raw: str) -> str:
    email = (raw or "").strip().lower()
    if len(email) > 160 or not _EMAIL_RE.match(email):
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_email", "message": "Please enter a valid email address."},
        )
    return email


# -------------------------------------------------------------- endpoints
@router.post("/register", status_code=201)
def register(body: RegisterIn, request: Request, response: Response, db: Annotated[Session, Depends(get_db)]):
    s = get_settings()
    if not s.allow_registration:
        raise HTTPException(
            status_code=403,
            detail={"code": "registration_disabled", "message": "New account registration is currently disabled."},
        )
    _check_origin_or_403(request)
    _enforce_rate_limit(request, "register", s.auth_rate_limit_register_per_min)

    username = _validate_username(body.username)
    email = _validate_email(body.email)
    full_name = _clean_text(body.full_name)[:128]
    if not full_name:
        raise HTTPException(status_code=422, detail={"code": "invalid_name", "message": "Full name is required."})
    if len(body.password) < 10 or len(body.password) > 128 or not body.password.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": "weak_password", "message": "Password must be between 10 and 128 characters."},
        )

    # Never allow claiming any existing username or email — including legacy accounts (password_hash=None).
    existing = db.query(User.id).filter(
        (func.lower(User.username) == username) | (func.lower(User.email) == email)
    ).first()
    if existing:
        raise HTTPException(
            status_code=409,
            detail={"code": "account_exists", "message": "An account with that username or email already exists."},
        )

    user = User(
        username=username,
        email=email,
        full_name=full_name,
        password_hash=hash_password(body.password),
        role="researcher",  # never accept a role from client input
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail={"code": "account_exists", "message": "An account with that username or email already exists."},
        ) from exc
    db.refresh(user)
    _sess, csrf_token = _create_session(db, user, request, response)
    log.info("Registered user id=%s username=%s", user.id, user.username)
    return {"user": user_dict(user), "csrf_token": csrf_token}


@router.post("/login")
def login(body: LoginIn, request: Request, response: Response, db: Annotated[Session, Depends(get_db)]):
    s = get_settings()
    _check_origin_or_403(request)
    identifier = (body.identifier or body.username or body.email or "").strip().lower()
    _enforce_rate_limit(request, "login", s.auth_rate_limit_login_per_min, extra_key=identifier or None)

    generic_err = HTTPException(
        status_code=401,
        detail={"code": "invalid_credentials", "message": "Invalid username/email or password."},
    )
    if not identifier or not body.password:
        verify_password(body.password or "", None)
        raise generic_err

    user = db.query(User).filter(
        (func.lower(User.username) == identifier) | (func.lower(User.email) == identifier)
    ).first()
    if not user or user.is_active is False:
        verify_password(body.password, None)
        raise generic_err
    if not verify_password(body.password, user.password_hash):
        raise generic_err

    # Transparent rehash if Argon2id parameters are updated in the future
    if user.password_hash and _hasher.check_needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
        db.commit()

    # Revoke any previous session cookie to prevent session fixation
    old_token = request.cookies.get(s.session_cookie_name)
    if old_token:
        old_sess = db.query(AuthSession).filter(AuthSession.token_hash == hash_token(old_token)).first()
        if old_sess and old_sess.revoked_at is None:
            old_sess.revoked_at = utcnow()
            db.commit()

    _sess, csrf_token = _create_session(db, user, request, response)
    log.info("Login succeeded user id=%s", user.id)
    return {"user": user_dict(user), "csrf_token": csrf_token}


@router.post("/logout")
def logout(request: Request, response: Response, db: Annotated[Session, Depends(get_db)]):
    pair = get_optional_auth(request, db)
    if pair:
        _user, sess = pair
        _verify_csrf_for_session(request, sess)
        sess.revoked_at = utcnow()
        db.commit()
    _clear_auth_cookies(response)
    return {"ok": True}


@router.get("/me")
def me(request: Request, response: Response, auth: Annotated[tuple[User, AuthSession], Depends(require_auth)],
       db: Annotated[Session, Depends(get_db)]):
    user, sess = auth
    s = get_settings()
    csrf_cookie = request.cookies.get(s.csrf_cookie_name)
    # Only rotate/re-issue CSRF cookie if missing; never weaken active binding
    csrf_token = csrf_cookie if (csrf_cookie and sess.csrf_token_hash and hmac.compare_digest(hash_token(csrf_cookie), sess.csrf_token_hash)) else None
    if not csrf_token:
        csrf_token = secrets.token_urlsafe(32)
        sess.csrf_token_hash = hash_token(csrf_token)
        db.commit()
        remaining = max(60, int((sess.expires_at - utcnow()).total_seconds()))
        response.set_cookie(
            key=s.csrf_cookie_name,
            value=csrf_token,
            max_age=remaining,
            path="/",
            secure=s.effective_cookie_secure,
            httponly=False,
            samesite=s.effective_cookie_samesite,
        )
    return {"authenticated": True, "user": user_dict(user), "csrf_token": csrf_token}


@router.get("/session")
def session_status(request: Request, db: Annotated[Session, Depends(get_db)]):
    """Non-error session check used by public pages so anonymous visitors get 200 instead of 401 console errors."""
    pair = get_optional_auth(request, db)
    s = get_settings()
    if not pair:
        return {
            "authenticated": False,
            "user": None,
            "allow_registration": s.allow_registration,
            "demo_enabled": s.demo_enabled,
        }
    user, _sess = pair
    return {
        "authenticated": True,
        "user": user_dict(user),
        "allow_registration": s.allow_registration,
        "demo_enabled": s.demo_enabled,
    }


@router.patch("/me")
def update_profile(body: ProfilePatch, user: Annotated[User, Depends(require_user_mutation)],
                   db: Annotated[Session, Depends(get_db)]):
    clean = _clean_text(body.full_name)[:128]
    if not clean:
        raise HTTPException(status_code=422, detail={"code": "invalid_name", "message": "Full name is required."})
    user.full_name = clean
    db.commit()
    db.refresh(user)
    return {"user": user_dict(user)}


# --------------------------------------------------------------- admin CLI
def _cli() -> int:
    from backend.database import SessionLocal, init_db

    ap = argparse.ArgumentParser(description="OceanInsight account administration")
    ap.add_argument("--promote-admin", metavar="USERNAME", help="Grant admin role to an existing registered user")
    ap.add_argument("--promote-expert", metavar="USERNAME", help="Grant expert reviewer role to an existing user")
    ap.add_argument("--demote", metavar="USERNAME", help="Reset user role to researcher")
    args = ap.parse_args()

    init_db()
    target = args.promote_admin or args.promote_expert or args.demote
    if not target:
        ap.print_help()
        return 1
    new_role = "admin" if args.promote_admin else ("expert" if args.promote_expert else "researcher")
    with SessionLocal() as db:
        user = db.query(User).filter(func.lower(User.username) == target.strip().lower()).first()
        if not user:
            print(f"User '{target}' not found.", file=sys.stderr)
            return 1
        if not user.password_hash:
            print(f"User '{target}' is a legacy account without a password and cannot be promoted.", file=sys.stderr)
            return 1
        user.role = new_role
        db.commit()
        print(f"Updated '{user.username}' role -> '{new_role}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
