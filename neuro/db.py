"""
Lightweight SQLite persistence for NeuroDetect.

Tables
------
users      : id, full_name, email (unique), password_hash, role,
             hospital, phone, created_at
patients   : id, doctor_id -> users.id, patient_code (per-doctor),
             full_name, age, gender, contact, notes, created_at
analyses   : id, user_id, patient_id -> patients.id (nullable, legacy=NULL),
             filename, file_meta(JSON), features(JSON),
             alz_result(JSON), dep_result(JSON), created_at

Raw EEG uploads are processed then deleted (see app.py); only metadata,
extracted features and results are persisted.

Doctor-centered model: every patient belongs to a doctor (users.role =
'doctor'); analyses are scoped to a patient. Pre-existing analyses keep
patient_id = NULL and surface as "Unassigned" / legacy records.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


@contextmanager
def _connect(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _utcnow_iso():
    """Naive UTC ISO text retained for backward-compatible display/storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _column_names(conn, table):
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _migrate(conn):
    """Additive, idempotent schema upgrades for pre-existing databases.

    Safe to run on every startup: each change is applied only when missing,
    so existing users/analyses rows are never dropped or rewritten. SQLite
    cannot add a UNIQUE/column constraint via ALTER, so email uniqueness stays
    enforced in app logic and patient_id is added as a nullable FK column.
    """
    user_cols = _column_names(conn, "users")
    if "role" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'doctor'")
    if "hospital" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN hospital TEXT")
    if "phone" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN phone TEXT")

    analysis_cols = _column_names(conn, "analyses")
    if "patient_id" not in analysis_cols:
        # Nullable FK: legacy analyses stay valid with patient_id = NULL.
        conn.execute("ALTER TABLE analyses ADD COLUMN patient_id INTEGER REFERENCES patients(id)")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_patients_doctor ON patients(doctor_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_patient ON analyses(patient_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id)")


def init_db(db_path):
    with _connect(db_path) as conn:
        # Fresh databases get the full schema here; existing ones match the old
        # CREATE (no-op) and are upgraded by _migrate() below. The patients
        # table is created before _migrate so the analyses FK can reference it.
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name     TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role          TEXT NOT NULL DEFAULT 'doctor',
                hospital      TEXT,
                phone         TEXT,
                created_at    TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS patients (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                doctor_id    INTEGER NOT NULL,
                patient_code TEXT NOT NULL,
                full_name    TEXT NOT NULL,
                age          INTEGER,
                gender       TEXT,
                contact      TEXT,
                notes        TEXT,
                created_at   TEXT NOT NULL,
                UNIQUE (doctor_id, patient_code),
                FOREIGN KEY (doctor_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS analyses (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL,
                patient_id  INTEGER,
                filename    TEXT NOT NULL,
                file_meta   TEXT,
                features    TEXT,
                alz_result  TEXT,
                dep_result  TEXT,
                created_at  TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            );
            """
        )
        _migrate(conn)


# --- users ------------------------------------------------------------------
def create_user(db_path, full_name, email, password_hash,
                hospital=None, phone=None, role="doctor"):
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, role, hospital, phone, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (full_name, email.lower().strip(), password_hash, role, hospital, phone,
              _utcnow_iso()),
        )
        return cur.lastrowid


def get_user_by_email(db_path, email):
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.lower().strip(),)
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(db_path, user_id):
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


# --- patients ---------------------------------------------------------------
def _next_patient_code(conn, doctor_id):
    """Next sequential code (P001, P002, ...) scoped to a single doctor.

    Computed inside the caller's transaction so the read + insert are atomic.
    """
    rows = conn.execute(
        "SELECT patient_code FROM patients WHERE doctor_id = ?", (doctor_id,)
    ).fetchall()
    max_n = 0
    for r in rows:
        code = (r["patient_code"] or "").strip().upper()
        if code.startswith("P") and code[1:].isdigit():
            max_n = max(max_n, int(code[1:]))
    return f"P{max_n + 1:03d}"


def create_patient(db_path, doctor_id, full_name, age=None, gender=None,
                   contact=None, notes=None):
    with _connect(db_path) as conn:
        code = _next_patient_code(conn, doctor_id)
        cur = conn.execute(
            "INSERT INTO patients (doctor_id, patient_code, full_name, age, gender, "
            "contact, notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (doctor_id, code, full_name, age, gender, contact, notes,
              _utcnow_iso()),
        )
        return cur.lastrowid


def get_patient(db_path, patient_id):
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    return dict(row) if row else None


def list_patients_for_doctor(db_path, doctor_id):
    """All of a doctor's patients, newest first, with their analysis counts."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM analyses a WHERE a.patient_id = p.id) AS n_analyses "
            "FROM patients p WHERE p.doctor_id = ? ORDER BY p.id DESC",
            (doctor_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def update_patient(db_path, patient_id, **fields):
    """Update editable demographic columns for a patient."""
    allowed = {"full_name", "age", "gender", "contact", "notes"}
    sets, vals = [], []
    for k, v in fields.items():
        if k in allowed:
            sets.append(f"{k} = ?")
            vals.append(v)
    if not sets:
        return
    vals.append(patient_id)
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE patients SET {', '.join(sets)} WHERE id = ?", vals)


# --- analyses ---------------------------------------------------------------
def create_analysis(db_path, user_id, filename, file_meta, patient_id=None):
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO analyses (user_id, patient_id, filename, file_meta, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, patient_id, filename, json.dumps(file_meta),
              _utcnow_iso()),
        )
        return cur.lastrowid


def update_analysis(db_path, analysis_id, **fields):
    """Update JSON columns (features / alz_result / dep_result)."""
    allowed = {"features", "alz_result", "dep_result"}
    sets, vals = [], []
    for k, v in fields.items():
        if k in allowed:
            sets.append(f"{k} = ?")
            vals.append(json.dumps(v))
    if not sets:
        return
    vals.append(analysis_id)
    with _connect(db_path) as conn:
        conn.execute(f"UPDATE analyses SET {', '.join(sets)} WHERE id = ?", vals)


def get_analysis(db_path, analysis_id):
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    for col in ("file_meta", "features", "alz_result", "dep_result"):
        d[col] = json.loads(d[col]) if d.get(col) else None
    return d


def list_analyses(db_path, user_id, limit=25, patient_id=None):
    """List a doctor's analyses (optionally one patient's), newest first.

    Each row carries the linked patient's name/code via LEFT JOIN; legacy
    rows (patient_id IS NULL) return NULLs there and read as "Unassigned".
    """
    q = (
        "SELECT a.id, a.filename, a.created_at, a.alz_result, a.dep_result, "
        "a.patient_id, p.full_name AS patient_name, p.patient_code AS patient_code "
        "FROM analyses a LEFT JOIN patients p ON a.patient_id = p.id "
        "WHERE a.user_id = ? "
    )
    params = [user_id]
    if patient_id is not None:
        q += "AND a.patient_id = ? "
        params.append(patient_id)
    q += "ORDER BY a.id DESC LIMIT ?"
    params.append(limit)
    with _connect(db_path) as conn:
        rows = conn.execute(q, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["alz_result"] = json.loads(d["alz_result"]) if d["alz_result"] else None
        d["dep_result"] = json.loads(d["dep_result"]) if d["dep_result"] else None
        out.append(d)
    return out


def count_analyses_for_doctor(db_path, user_id):
    with _connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM analyses WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
