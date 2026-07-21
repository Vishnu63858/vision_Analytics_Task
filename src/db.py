"""
Local database layer (SQLite).

In the real product this would be the Goa Police ITMS server. For the prototype
a single-file SQLite database does the same job: it permanently records every
violation ("complaint") we raise. No server to install — the file lives in db/.
"""
import sqlite3
from datetime import datetime
from . import config
from .logger import get

log = get("DB")


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.debug("Opening SQLite connection -> %s", config.DB_PATH)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


_COLUMNS = {
    "id":             "INTEGER PRIMARY KEY AUTOINCREMENT",
    "created_at":     "TEXT NOT NULL",
    "source_video":   "TEXT NOT NULL",
    "frame_no":       "INTEGER NOT NULL",
    "vehicle_class":  "TEXT NOT NULL",
    "plate_text":     "TEXT",
    "plate_conf":     "REAL",             # ANPR confidence 0-1
    "violation_type": "TEXT NOT NULL",
    "violation_code": "TEXT",
    "detail":         "TEXT",             # extra context (e.g. accident detail)
    "narration":      "TEXT",             # VLM plain-language description of the issue
    "vlm_type":       "TEXT",             # VLM's identified issue type
    "vlm_confidence": "REAL",             # VLM confidence 0-1
    "location":       "TEXT",
    "evidence_image": "TEXT",
    "evidence_clip":  "TEXT",
    "challan_pdf":    "TEXT",
    "track_age":      "INTEGER",          # frames the vehicle was tracked (confidence signal)
    "status":         "TEXT DEFAULT 'PENDING_REVIEW'",
    "reviewed_at":    "TEXT",             # when a human reviewed it
    "reviewer":       "TEXT",             # who reviewed it
    "review_note":    "TEXT",             # reviewer's note / reason
}


def init_db():
    """Create the violations + jobs tables (and add any missing columns)."""
    log.info("Ensuring 'violations' and 'jobs' tables exist with current schema")
    with connect() as conn:
        cols_sql = ",\n                ".join(f"{c} {d}" for c, d in _COLUMNS.items())
        conn.execute(f"CREATE TABLE IF NOT EXISTS violations (\n                {cols_sql}\n            )")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                video           TEXT NOT NULL,
                status          TEXT DEFAULT 'QUEUED',   -- QUEUED|PROCESSING|DONE|FAILED
                total_frames    INTEGER DEFAULT 0,
                processed       INTEGER DEFAULT 0,
                violations      INTEGER DEFAULT 0,
                created_at      TEXT,
                finished_at     TEXT
            )
            """
        )
        # lightweight migration: add columns that an older DB file is missing
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(violations)")}
        for col, decl in _COLUMNS.items():
            if col not in existing:
                # strip PRIMARY KEY / NOT NULL clauses that ALTER cannot apply
                simple = decl.split(" DEFAULT")[0].replace("NOT NULL", "").split("PRIMARY")[0].strip()
                log.info("Migrating DB: adding missing column '%s'", col)
                conn.execute(f"ALTER TABLE violations ADD COLUMN {col} {simple}")
        conn.commit()


def raise_complaint(**fields):
    """Insert one violation row. Returns the new row id (the challan number)."""
    fields.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    cols = ", ".join(fields)
    qs   = ", ".join("?" for _ in fields)
    log.debug("INSERT violation: class=%s plate=%s type=%s",
              fields.get("vehicle_class"), fields.get("plate_text"),
              fields.get("violation_type"))
    with connect() as conn:
        cur = conn.execute(
            f"INSERT INTO violations ({cols}) VALUES ({qs})", tuple(fields.values())
        )
        conn.commit()
        log.info("Complaint stored in DB with id=%s (this is the challan number)",
                 cur.lastrowid)
        return cur.lastrowid


def set_challan_pdf(challan_id, pdf_path):
    """Record the generated PDF path against an existing complaint."""
    log.debug("Linking challan PDF to complaint id=%s", challan_id)
    with connect() as conn:
        conn.execute("UPDATE violations SET challan_pdf = ? WHERE id = ?",
                     (pdf_path, challan_id))
        conn.commit()


def update_violation(challan_id, **fields):
    """Update arbitrary columns on a violation (e.g. VLM narration)."""
    fields = {k: v for k, v in fields.items() if k in _COLUMNS}
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as conn:
        conn.execute(f"UPDATE violations SET {sets} WHERE id=?",
                     (*fields.values(), challan_id))
        conn.commit()
    log.debug("Updated violation #%s fields: %s", challan_id, list(fields))


def set_review(challan_id, status, reviewer, note=None):
    """Record a human's review decision (approve/reject) on a violation."""
    log.info("Review decision on id=%s -> %s by %s", challan_id, status, reviewer)
    with connect() as conn:
        conn.execute(
            "UPDATE violations SET status=?, reviewer=?, review_note=?, "
            "reviewed_at=? WHERE id=?",
            (status, reviewer, note,
             datetime.now().isoformat(timespec="seconds"), challan_id))
        conn.commit()


def get_violation(challan_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM violations WHERE id=?",
                           (challan_id,)).fetchone()
        return dict(row) if row else None


def by_status(status):
    with connect() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM violations WHERE status=? ORDER BY id", (status,))]
    log.debug("by_status(%s) -> %d row(s)", status, len(rows))
    return rows


def all_violations():
    with connect() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM violations ORDER BY id DESC"
        )]
    log.debug("all_violations() -> %d row(s)", len(rows))
    return rows


# ── Jobs (upload processing tracking — powers the UI progress indicator) ─────

def create_job(video):
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO jobs (video, status, created_at) VALUES (?, 'QUEUED', ?)",
            (video, datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        log.info("Job #%s created for %s", cur.lastrowid, video)
        return cur.lastrowid


def update_job(job_id, **fields):
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as conn:
        conn.execute(f"UPDATE jobs SET {sets} WHERE id=?",
                     (*fields.values(), job_id))
        conn.commit()


def finish_job(job_id, violations, status="DONE"):
    with connect() as conn:
        conn.execute("UPDATE jobs SET status=?, violations=?, finished_at=? WHERE id=?",
                     (status, violations,
                      datetime.now().isoformat(timespec="seconds"), job_id))
        conn.commit()
    log.info("Job #%s %s (%s violations)", job_id, status, violations)


def list_jobs(limit=20):
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]


def get_job(job_id):
    with connect() as conn:
        r = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(r) if r else None


def fail_stale_jobs():
    """Mark any QUEUED/PROCESSING job as FAILED.

    A detector runs as a subprocess of the API server. If the server restarts,
    that subprocess dies but its job row is left mid-flight — so the UI shows a
    progress bar stuck forever. Called once on startup to clean those up.
    Returns the number of jobs fixed.
    """
    with connect() as conn:
        cur = conn.execute(
            "UPDATE jobs SET status='FAILED', finished_at=? "
            "WHERE status IN ('QUEUED', 'PROCESSING')",
            (datetime.now().isoformat(timespec="seconds"),))
        conn.commit()
        n = cur.rowcount
    if n:
        log.warning("fail_stale_jobs: marked %d orphaned job(s) as FAILED", n)
    return n
