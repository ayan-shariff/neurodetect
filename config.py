"""
NeuroDetect – application configuration.

All tunable constants live here so the EEG pipeline, the ML model and the
web layer stay consistent with each other.
"""
import os
import secrets

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _load_or_create_secret_key():
    """Return a stable Flask signing key for local runs.

    Deployments can (and should) provide ``SECRET_KEY`` explicitly.  The
    project is also expected to work after a plain ``python app.py``, so local
    runs keep a randomly generated key in an ignored file instead of leaving
    Flask sessions disabled or shipping a shared hard-coded key.
    """
    configured = os.environ.get("SECRET_KEY")
    if configured:
        return configured

    secret_path = os.environ.get(
        "NEURODETECT_SECRET_FILE",
        os.path.join(BASE_DIR, "data", ".secret_key"),
    )
    try:
        with open(secret_path, encoding="utf-8") as handle:
            saved = handle.read().strip()
        if saved:
            return saved
    except (FileNotFoundError, OSError):
        pass

    generated = secrets.token_urlsafe(48)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(secret_path)), exist_ok=True)
        # Exclusive creation prevents two first-start processes from silently
        # replacing each other's key.
        fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another process won the first-start race; use the key it wrote.
        try:
            with open(secret_path, encoding="utf-8") as handle:
                saved = handle.read().strip()
            return saved or generated
        except OSError:
            return generated
    except OSError:
        # Read-only deployments still start, but should set SECRET_KEY so the
        # value remains stable across process restarts/workers.
        return generated

    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(generated)
    return generated


class Config:
    # --- Flask / security ---------------------------------------------------

    SECRET_KEY = _load_or_create_secret_key()
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # --- Paths --------------------------------------------------------------
    DATA_DIR = os.path.join(BASE_DIR, "data")
    UPLOAD_DIR = os.environ.get("NEURODETECT_UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))
    SAMPLE_DIR = os.path.join(DATA_DIR, "sample")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    # Optional overrides make automated checks/deployments use isolated storage
    # without ever copying or rewriting the production database.
    DB_PATH = os.environ.get("NEURODETECT_DB_PATH", os.path.join(BASE_DIR, "neurodetect.db"))

    # --- Uploads ------------------------------------------------------------
    # Formats that the MNE-based loader in neuro/eeg_io.py can actually read.
    ALLOWED_EXTENSIONS = {".edf", ".bdf", ".set", ".fif", ".vhdr", ".gdf"}
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB upload ceiling

    # --- Model artifacts ----------------------------------------------------
    ALZ_MODEL_PATH = os.path.join(MODELS_DIR, "alzheimer_centroid.joblib")
    SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
    METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")


def ensure_dirs():
    for d in (Config.DATA_DIR, Config.UPLOAD_DIR, Config.SAMPLE_DIR, Config.MODELS_DIR):
        os.makedirs(d, exist_ok=True)
