"""Django settings for the docintel web UI. Django has no database of its own here (no ORM models,
no migrations, no sessions/auth): the pipeline store is owned by `docintel/schema.sql`."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from docintel.config import get_settings

BASE_DIR = Path(__file__).resolve().parent


def _secret_key() -> str:
    env = os.environ.get("DOCINTEL_WEB_SECRET")
    if env:
        return env
    path = get_settings().data_dir / "web_secret.key"
    try:
        key = path.read_text(encoding="ascii").strip()
        if len(key) >= 40:
            return key
    except OSError:
        pass
    key = secrets.token_urlsafe(64)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(key)
    except OSError:
        pass  # an unwritable data dir still gets a working (per-process) key
    return key


SECRET_KEY = _secret_key()
DEBUG = os.environ.get("DOCINTEL_WEB_DEBUG", "") == "1"
ALLOWED_HOSTS = ["127.0.0.1", "localhost", "[::1]"] + [
    h.strip() for h in os.environ.get("DOCINTEL_WEB_ALLOWED_HOSTS", "").split(",") if h.strip()
]

INSTALLED_APPS = ["django.contrib.staticfiles", "docintel.web"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "docintel.web.middleware.SecurityHeadersMiddleware",
]
ROOT_URLCONF = "docintel.web.urls"
WSGI_APPLICATION = "docintel.web.wsgi.application"
ASGI_APPLICATION = "docintel.web.asgi.application"
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "autoescape": True,
            "context_processors": ["django.template.context_processors.request"],
            "builtins": ["docintel.web.templatetags.docintel_web"],
        },
    }
]

DATABASES: dict = {}  # the pipeline store is read through docintel.db.connect(), not the ORM
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

STATIC_URL = "static/"
STATICFILES_DIRS: list = []

# The sample message is ~50 MB; anything above 2.5 MB is spooled to a temporary file by Django.
MAX_EML_BYTES = int(os.environ.get("DOCINTEL_WEB_MAX_UPLOAD_MB", "200")) * 1024 * 1024
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_EML_BYTES
FILE_UPLOAD_MAX_MEMORY_SIZE = 2_621_440
FILE_UPLOAD_HANDLERS = ["django.core.files.uploadhandler.TemporaryFileUploadHandler"]

CSRF_COOKIE_HTTPONLY = True
CSRF_COOKIE_SAMESITE = "Strict"
X_FRAME_OPTIONS = "DENY"
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"

USE_TZ = True
TIME_ZONE = "UTC"
USE_I18N = False
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": "WARNING"},
    "loggers": {"django.server": {"handlers": ["console"], "level": "INFO", "propagate": False}},
}
