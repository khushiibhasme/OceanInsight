"""Application configuration.

All runtime configuration comes from environment variables (prefix ``OI_``) or
the ``.env`` file in the project root.  Nothing sensitive is hard-coded.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The version of this code. It is not a setting: a ".env" file kept from an
# earlier installation must not make a newer build report an older number.
APP_VERSION = "1.3.0"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="OI_",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -------------------------------------------------------
    app_name: str = "OceanInsight"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"
    log_level: str = "info"

    # --- database ----------------------------------------------------------
    db_engine: str = "sqlite"  # "sqlite" (default, zero-config) or "mysql"
    database_url: str | None = None  # explicit SQLAlchemy URL overrides everything
    sqlite_path: str = "database/oceaninsight.db"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "oceaninsight"
    mysql_password: str = ""
    mysql_database: str = "oceaninsight"

    # --- storage -----------------------------------------------------------
    upload_dir: str = "uploads"
    report_dir: str = "reports"
    data_dir: str = "data"
    models_dir: str = "ai/models"

    # --- upload validation -------------------------------------------------
    max_upload_mb: int = 25
    allowed_extensions: str = "jpg,jpeg,png,tif,tiff,bmp,webp"
    # 64 px, as in every earlier version. A registered classifier that was trained on
    # smaller single-organism images lowers this to its own minimum (never raises it):
    # backend/services/validation.effective_min_image_side.
    min_image_side: int = 64
    max_image_side: int = 12000
    max_image_pixels: int = 40_000_000  # decompression-bomb guard (40 MP)

    # --- resource & concurrency limits -------------------------------------
    max_request_body_mb: int = 28       # slightly above max_upload_mb for multipart overhead
    max_json_body_mb: int = 2
    max_concurrent_analyses: int = 2
    max_storage_mb: int = 0             # 0 = unlimited; set e.g. 250 on small hosts
    max_samples_per_user: int = 0       # 0 = unlimited; set e.g. 50 for public signups

    # --- authentication & sessions -----------------------------------------
    session_cookie_name: str = "oi_session"
    csrf_cookie_name: str = "oi_csrf"
    session_ttl_hours: int = 168        # 7 days
    cookie_secure: bool | None = None   # None => True in production, False in dev/test
    cookie_samesite: str = "lax"        # lax | strict | none
    allow_registration: bool = True
    auth_rate_limit_login_per_min: int = 10
    auth_rate_limit_register_per_min: int = 5
    admin_usernames: str = ""           # comma-separated usernames granted admin role at runtime
    trust_proxy_headers: bool = False   # set True only behind a trusted reverse proxy (e.g. Render)

    # --- public read-only portfolio demo -----------------------------------
    demo_enabled: bool = True

    # --- analysis ----------------------------------------------------------
    default_confidence_threshold: float = 0.50
    similarity_match_threshold: float = 0.85
    similarity_top_k: int = 5
    max_detections: int = 300
    inference_max_side: int = 1600
    demo_classifier: str = "morphology"  # "morphology" | "unknown_only"
    embedding_backend: str = "handcrafted"  # "handcrafted" | "resnet18"
    # --- trained classifier (only used when one is registered in ai/models) ----
    classifier_backend: str = "auto"        # "auto" | "opencv" | "onnxruntime"
    single_max_short_side: int = 320        # frame_mode=auto: shorter side below this = one organism per image

    # --- derived helpers ---------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower().startswith("prod")

    @property
    def effective_cookie_secure(self) -> bool:
        return self.cookie_secure if self.cookie_secure is not None else self.is_production

    @property
    def effective_cookie_samesite(self) -> str:
        val = self.cookie_samesite.strip().lower()
        return val if val in ("lax", "strict", "none") else "lax"

    @property
    def admin_username_set(self) -> set[str]:
        return {u.strip().lower() for u in self.admin_usernames.split(",") if u.strip()}

    @property
    def app_version(self) -> str:
        return APP_VERSION

    @property
    def root(self) -> Path:
        return PROJECT_ROOT

    def path(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def upload_path(self) -> Path:
        return self.path(self.upload_dir)

    @property
    def report_path(self) -> Path:
        return self.path(self.report_dir)

    @property
    def data_path(self) -> Path:
        return self.path(self.data_dir)

    @property
    def models_path(self) -> Path:
        return self.path(self.models_dir)

    @property
    def frontend_path(self) -> Path:
        return PROJECT_ROOT / "frontend"

    @property
    def allowed_extension_set(self) -> set[str]:
        return {e.strip().lower().lstrip(".") for e in self.allowed_extensions.split(",") if e.strip()}

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        if self.db_engine.lower() == "mysql":
            from urllib.parse import quote_plus

            pw = quote_plus(self.mysql_password)
            return (
                f"mysql+pymysql://{self.mysql_user}:{pw}@{self.mysql_host}:{self.mysql_port}/"
                f"{self.mysql_database}?charset=utf8mb4"
            )
        db_file = self.path(self.sqlite_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_file.as_posix()}"

    @property
    def is_sqlite(self) -> bool:
        return self.sqlalchemy_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
