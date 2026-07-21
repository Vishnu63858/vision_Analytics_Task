"""
BACKEND API (FastAPI) — the industry-standard backend for the dashboard.

Why FastAPI: async, automatic OpenAPI docs at /docs, type-validated, and it
reuses all our existing Python (db, review, detect) directly. It serves:
  * a JSON API under /api/*   (consumed by the React frontend)
  * the built React app from web/dist  (single URL, no CORS in production)
  * evidence files and challan PDFs

Deep logging: every request is logged with the [API] tag (method, path, time)
to console + logs/app.log, and each handler logs what it does. Run:

    PORT=5050 .venv/bin/python -m src.api      # http://172.16.150.115:5050
    # interactive API docs at  /docs

Upload flow (industry-shaped): browser -> POST /api/upload -> save to
data/videos -> create a JOB row -> spawn `src.detect --job-id N` worker ->
frontend polls /api/jobs for live progress -> violations land in /api/violations.
"""
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from . import config, db, review, understand
from .logger import setup, get

setup()
log = get("API")

app = FastAPI(title="visionAnalytics API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}


# ── evidence URL helpers ─────────────────────────────────────────────────────
# The DB stores evidence as a filesystem path (often absolute) whose filename
# can contain spaces, apostrophes and '#'. A browser treats '#' as a URL
# fragment, so an un-encoded src like `/evidence/clip ... #shorts.mp4` is CHOPPED
# at the '#' and 404s — this was the "videos not visible" bug. We therefore hand
# the frontend a fully percent-encoded URL so it never has to guess the encoding.
def _evi_url(stored_path):
    if not stored_path:
        return None
    return "/evidence/" + quote(Path(stored_path).name)


def _decorate(row):
    """Attach browser-ready, URL-encoded media links to a violation row."""
    if not row:
        return row
    row["evidence_clip_url"] = _evi_url(row.get("evidence_clip"))
    row["evidence_image_url"] = _evi_url(row.get("evidence_image"))
    row["fine_amount"] = config.fine_for(row.get("violation_type"))
    return row


@app.on_event("startup")
def _startup():
    db.init_db()
    # A job left QUEUED/PROCESSING is orphaned — its detector subprocess died
    # with the previous server, so its progress bar would hang forever. Fail it.
    stale = db.fail_stale_jobs()
    if stale:
        log.warning("Marked %d orphaned job(s) FAILED on startup (worker died "
                    "with previous server)", stale)
    log.info("=== API starting; DB ready ===")


@app.middleware("http")
async def _log_requests(request: Request, call_next):
    t0 = time.time()
    log.info("HTTP %s %s", request.method, request.url.path)
    try:
        resp = await call_next(request)
    except Exception as e:
        log.exception("Unhandled error on %s %s: %s", request.method, request.url.path, e)
        raise
    log.debug("  -> %s in %.0fms", resp.status_code, (time.time() - t0) * 1000)
    return resp


# ── API: violations / review ────────────────────────────────────────────────
@app.get("/api/violations")
def api_violations(status: str | None = None):
    rows = [_decorate(r) for r in (db.by_status(status) if status else db.all_violations())]
    with_clip = sum(1 for r in rows if r.get("evidence_clip_url"))
    log.info("Returning %d violations (status=%s, %d with playable clip)",
             len(rows), status or "ALL", with_clip)
    return rows


@app.get("/api/violations/{vid}")
def api_violation(vid: int):
    v = db.get_violation(vid)
    if not v:
        raise HTTPException(404, "not found")
    return _decorate(v)


@app.post("/api/violations/{vid}/approve")
def api_approve(vid: int, reviewer: str = Form("web-officer"), note: str = Form("")):
    log.info("APPROVE id=%s by %s", vid, reviewer)
    review.approve(vid, reviewer, note)
    return _decorate(db.get_violation(vid))


@app.post("/api/violations/{vid}/reject")
def api_reject(vid: int, reviewer: str = Form("web-officer"), note: str = Form("")):
    log.info("REJECT id=%s by %s", vid, reviewer)
    review.reject(vid, reviewer, note)
    return _decorate(db.get_violation(vid))


# ── API: stats ──────────────────────────────────────────────────────────────
@app.get("/api/stats")
def api_stats():
    rows = db.all_violations()
    by_status, by_type = {}, {}
    for v in rows:
        by_status[v["status"]] = by_status.get(v["status"], 0) + 1
        by_type[v["violation_type"]] = by_type.get(v["violation_type"], 0) + 1
    return {"total": len(rows), "by_status": by_status, "by_type": by_type,
            "pending": len(db.by_status(config.STATUS_PENDING))}


# ── API: live configuration (powers the Settings page) ──────────────────────
@app.get("/api/config")
def api_config():
    """Expose the live backend configuration (from src/config.py) so the
    Settings page reflects the real running system, not hardcoded values."""
    return {
        "detector": {
            "model": config.YOLO_MODEL,
            "confidence": config.CONFIDENCE,
            "tracker": config.TRACKER,
            "ocr_engine": config.OCR_ENGINE,
            "plate_detector": "YOLOv11n (trained)" if config.PLATE_DETECTOR else "heuristic",
            "vehicle_classes": list(config.VEHICLE_CLASSES.values()),
            "min_track_age_frames": config.MIN_TRACK_AGE_FRAMES,
            "line_crossing": config.ENABLE_LINE_CROSSING,
            "line_orientation": config.LINE_ORIENTATION,
        },
        "vlm": {
            "enabled": config.USE_VLM,
            "model": config.VLM_MODEL,
            "frames": config.VLM_FRAMES,
            "key_present": understand.available(),
        },
        "evidence": {
            "clip_before_s": config.CLIP_SECONDS_BEFORE,
            "clip_after_s": config.CLIP_SECONDS_AFTER,
        },
        "enforcement": {
            "location": config.LOCATION_NAME,
            "mva_code": config.VIOLATION_CODE,
            "fine_currency": config.FINE_CURRENCY,
            "fine_default": config.FINE_DEFAULT,
            "fines": config.FINE_AMOUNTS,
        },
        "storage": {
            "videos": str(config.VIDEO_DIR),
            "evidence": str(config.EVIDENCE),
            "challans": str(config.CHALLAN),
            "db": str(config.DB_PATH),
        },
    }


# ── API: jobs (upload + progress) ───────────────────────────────────────────
@app.get("/api/jobs")
def api_jobs():
    return db.list_jobs()


@app.post("/api/upload")
async def api_upload(video: UploadFile = File(...)):
    ext = Path(video.filename).suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported type '{ext}'")
    config.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    safe = Path(video.filename).name
    dest = config.VIDEO_DIR / safe
    data = await video.read()
    dest.write_bytes(data)
    log.info("UPLOAD received: %s (%d KB) -> %s", safe, len(data) // 1024, dest)

    job_id = db.create_job(safe)
    job_log = config.ROOT / "logs" / f"job_{dest.stem}.log"
    with open(job_log, "w") as jl:
        subprocess.Popen(
            [sys.executable, "-m", "src.detect", str(dest), "--job-id", str(job_id)],
            cwd=str(config.ROOT), stdout=jl, stderr=subprocess.STDOUT)
    log.info("Detection worker started for job #%s (log -> %s)", job_id, job_log)
    return {"job_id": job_id, "video": safe, "status": "PROCESSING"}


# ── files: evidence images/clips + challan PDFs ─────────────────────────────
@app.get("/evidence/{fname}")
def evidence(fname: str):
    # fname arrives already %-decoded by the framework; deep-log it so a chopped
    # or mismatched filename is obvious in the logs (this is how we caught the
    # '#shorts' truncation bug).
    p = (config.EVIDENCE / fname).resolve()
    inside = str(p).startswith(str(config.EVIDENCE.resolve()))
    if inside and p.exists():
        log.info("[EVIDENCE] 200  %r  (%d KB)", fname, p.stat().st_size // 1024)
        return FileResponse(str(p))
    log.warning("[EVIDENCE] 404  requested=%r  resolved=%s  (exists=%s, inside=%s)",
                fname, p, p.exists(), inside)
    raise HTTPException(404, "not found")


@app.get("/challan/{vid}")
def challan(vid: int):
    v = db.get_violation(vid)
    if not v or not v.get("challan_pdf"):
        raise HTTPException(404, "no challan")
    return FileResponse(v["challan_pdf"])


# ── serve the built React app (defined LAST so /api, /evidence, /challan win) ─
# This is an SPA: navigation happens client-side, so ANY non-API path must
# return index.html (so /review, /complaints, refreshes, and old bookmarked
# URLs all load the app instead of 404ing).
_DIST = config.ROOT / "web" / "dist"
if (_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def spa(full_path: str):
    if not _DIST.exists():
        return JSONResponse(
            {"message": "React build not found. Run: cd web && npm run build",
             "api_docs": "/docs"})
    if full_path.startswith("api/"):
        raise HTTPException(404, "unknown API route")
    # serve a real static file (favicon.svg, icons.svg, …) if it exists,
    candidate = _DIST / full_path
    if full_path and candidate.is_file():
        return FileResponse(str(candidate))
    # otherwise hand back the SPA entrypoint
    return FileResponse(str(_DIST / "index.html"))


def main():
    import uvicorn
    port = int(os.environ.get("PORT", "5050"))
    host = os.environ.get("HOST", "0.0.0.0")
    log.info("=== visionAnalytics API on http://%s:%d  (docs at /docs) ===", host, port)
    log.info("From your Windows laptop: http://172.16.150.109:%d", port)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()

