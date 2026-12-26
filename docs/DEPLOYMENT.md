# Deploying OceanInsight on Render

This guide explains how to deploy OceanInsight safely on Render using the
existing FastAPI application (which serves both the API and the static frontend).

## Important limitation of Render Free

**Render Free uses ephemeral local storage.** Every restart, sleep/spin-down
replacement, or redeploy wipes:

- the SQLite database (`database/oceaninsight.db`) — including registered accounts, sessions, samples, and reviews;
- uploaded images, analyzed overlays, and detection crops (`uploads/`);
- generated PDF reports (`reports/`).

**Do not advertise SQLite-based signup or uploaded files as durable on Render Free.**

## Safe Render Free setup (Read-Only Portfolio Demo)

The included [`render.yaml`](../render.yaml) configures OceanInsight for the
safest free-tier deployment:

- `OI_DEMO_ENABLED=true` — visitors can explore the isolated, read-only **Portfolio Demo** using the bundled phytoplankton images from `docs/examples/phyto/` analysed with the real registered model.
- `OI_ALLOW_REGISTRATION=false` — prevents visitors from creating accounts that would silently disappear on container restarts.
- `OI_COOKIE_SECURE=true`, `OI_ENVIRONMENT=production`, `OI_TRUST_PROXY_HEADERS=true`.
- Resource guards tuned for 512 MB RAM (`--workers 1`, `OI_MAX_CONCURRENT_ANALYSES=1`, `OI_MAX_UPLOAD_MB=10`, `OI_MAX_IMAGE_PIXELS=20000000`, `OI_MAX_STORAGE_MB=150`).

### Render service settings

- **Runtime:** Python `3.13.7` (also pinned in `.python-version`)
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  python -m backend.init_db && python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers --forwarded-allow-ips="*"
  ```
- **Health Check Path:** `/api/system/health`
- **CORS:** Because FastAPI serves both the API and frontend from the same origin, set `OI_CORS_ORIGINS` to your Render HTTPS URL (for example `https://your-service.onrender.com`). Never set `*` with cookie auth.

## Persistent production setup for real users

Before enabling `OI_ALLOW_REGISTRATION=true` for real researchers:

1. **Managed database:** Provision a persistent PostgreSQL (or MySQL) database instead of SQLite.
   - For PostgreSQL, add `psycopg[binary]` to `requirements.txt` and set `OI_DATABASE_URL` in Render environment variables (never commit credentials).
   - For MySQL, `PyMySQL` and `cryptography` are already installed; configure `OI_DB_ENGINE=mysql` and `OI_MYSQL_*` secrets (or `OI_DATABASE_URL`).
   - Run `python -m backend.init_db` on deploy to apply additive schema updates safely.
2. **Persistent file storage:**
   - Either attach a Render Persistent Disk and point `OI_UPLOAD_DIR` and `OI_REPORT_DIR` to the mount path (e.g., `/var/data/uploads`, `/var/data/reports`), **or**
   - Migrate `backend/services/storage.py` to S3-compatible object storage (Cloudflare R2, AWS S3, Backblaze B2) for horizontal scaling and multi-instance deployments.
3. **Admin account management:**
   - Register your personal account first, then promote it via a one-off shell command:
     ```bash
     python -m backend.auth --promote-admin <your-username>
     ```
   - Or set `OI_ADMIN_USERNAMES=<your-username>` in Render environment variables.
   - Legacy seeded accounts (such as `researcher`, which has `password_hash = NULL`) cannot log in and cannot be claimed by registration.
4. **Multi-worker / rate limiting:**
   - The built-in rate limiter and discovery map cache are in-memory per process, which fits `--workers 1`.
   - If scaling beyond one worker/instance, replace the rate limiter with Redis-backed throttling and keep background analysis in a dedicated job queue.
5. **Security checklist:**
   - Confirm HTTPS is enforced (`OI_COOKIE_SECURE=true`).
   - Verify `OI_ENVIRONMENT=production` (hides tracebacks and enables HSTS).
   - Confirm secrets (`.env`, database URLs) are NOT committed to GitHub.
   - Run the full pytest suite (including auth & isolation tests) before deploying.

## Local verification before deploying

```bash
# Install dependencies (including argon2-cffi)
pip install -r requirements.txt

# Apply additive schema updates safely (does not delete existing data)
python -m backend.init_db

# Start locally in development mode
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Run tests (uses isolated temporary databases and synthetic images)
pytest -v
```
