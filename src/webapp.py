"""
WEB DASHBOARD (frontend) — the human review + upload UI.

This is the browser layer over everything we built. It turns the CLI
Approve/Reject into clickable buttons and adds the industry-standard
"officer uploads a special video" flow.

Pages:
  /review     review queue: pending violations with evidence + Approve/Reject
  /complaints all violations, any status, with their challan
  /upload     upload a video -> saved -> detection runs in the background
  /evidence/<file>, /challan/<id>  serve evidence images/clips and PDFs

Industry mapping (answers "how does upload really work?"):
  browser --multipart POST--> this server --saves--> data/videos/  (= object storage)
        --spawns--> background `python -m src.detect`  (= job worker)
        --writes--> SQLite (= central DB) --> review queue (this page)
Real systems swap the local folder for S3/MinIO and the subprocess for a
job queue (Celery/RabbitMQ), but the SHAPE is identical.

Run:
    .venv/bin/python -m src.webapp        # then open http://127.0.0.1:5000
Every request is logged (layer tag [WEB]) to console + logs/app.log.
"""
import os
import subprocess
import sys
from pathlib import Path

from flask import (Flask, render_template, request, redirect, url_for,
                   send_from_directory, flash, abort)

from . import config, db, review
from .logger import setup, get

setup()
log = get("WEB")

app = Flask(__name__, template_folder=str(config.ROOT / "templates"))
app.secret_key = "prototype-not-secret"
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}


@app.before_request
def _log_request():
    log.info("HTTP %s %s", request.method, request.path)


@app.route("/")
def home():
    return redirect(url_for("review_queue"))


@app.route("/review")
def review_queue():
    pending = db.by_status(config.STATUS_PENDING)
    log.debug("Rendering review queue: %d pending", len(pending))
    return render_template("review.html", pending=pending, cfg=config)


@app.route("/review/<int:vid>/<decision>", methods=["POST"])
def review_decision(vid, decision):
    note = request.form.get("note", "")
    reviewer = request.form.get("reviewer") or "web-officer"
    log.info("Review action: id=%s decision=%s reviewer=%s", vid, decision, reviewer)
    if decision == "approve":
        review.approve(vid, reviewer, note)
        flash(f"Violation #{vid} APPROVED — e-challan issued.", "ok")
    elif decision == "reject":
        review.reject(vid, reviewer, note)
        flash(f"Violation #{vid} REJECTED — no fine.", "warn")
    else:
        abort(400)
    return redirect(url_for("review_queue"))


@app.route("/complaints")
def complaints():
    rows = db.all_violations()
    log.debug("Rendering complaints: %d total", len(rows))
    return render_template("complaints.html", rows=rows, cfg=config)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("video")
    if not file or not file.filename:
        flash("No file chosen.", "warn")
        return redirect(url_for("upload"))
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Unsupported type '{ext}'. Allowed: {', '.join(sorted(ALLOWED))}", "warn")
        return redirect(url_for("upload"))

    config.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    safe = Path(file.filename).name
    dest = config.VIDEO_DIR / safe
    file.save(str(dest))
    size_kb = dest.stat().st_size // 1024
    log.info("UPLOAD received: %s (%d KB) saved -> %s", safe, size_kb, dest)

    # spawn the detection pipeline as a background "job" (industry: queue worker)
    job_log = config.ROOT / "logs" / f"job_{dest.stem}.log"
    with open(job_log, "w") as jl:
        subprocess.Popen([sys.executable, "-m", "src.detect", str(dest)],
                         cwd=str(config.ROOT), stdout=jl, stderr=subprocess.STDOUT)
    log.info("Detection job started for %s (log -> %s)", safe, job_log)
    flash(f"Uploaded '{safe}'. Detection is running in the background — "
          f"refresh the Review Queue in ~30-60s to see flagged violations.", "ok")
    return redirect(url_for("review_queue"))


@app.route("/evidence/<path:fname>")
def evidence(fname):
    return send_from_directory(str(config.EVIDENCE), fname)


@app.route("/challan/<int:vid>")
def challan_pdf(vid):
    v = db.get_violation(vid)
    if not v or not v.get("challan_pdf"):
        abort(404)
    p = Path(v["challan_pdf"])
    return send_from_directory(str(p.parent), p.name)


def main():
    db.init_db()
    port = int(os.environ.get("PORT", "5050"))
    # Bind to 0.0.0.0 so the dashboard is reachable from other machines on the
    # LAN (e.g. your Windows laptop). Prototype only — not hardened for public
    # exposure. Override with HOST=127.0.0.1 to restrict to this machine.
    host = os.environ.get("HOST", "0.0.0.0")
    log.info("=== Web dashboard starting on http://%s:%d ===", host, port)
    log.info("From your Windows laptop, open:  http://172.16.150.115:%d", port)
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
