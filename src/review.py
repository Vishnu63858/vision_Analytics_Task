"""
Human-in-the-loop REVIEW tool — the trust layer.

The detector only QUEUES violations (status = PENDING_REVIEW). No fine is real
until a human looks at the evidence and approves it. This mirrors how automated
enforcement legally works in the US / EU: a person must confirm before a citation
is issued.

Usage:
    # list everything waiting for review (with evidence paths to open)
    .venv/bin/python -m src.review

    # approve a violation  -> generates the e-challan, marks COMPLAINT_RAISED
    .venv/bin/python -m src.review approve 1 --note "clear plate, valid"

    # reject a violation   -> marks REJECTED (false positive), no fine
    .venv/bin/python -m src.review reject 2 --note "tracker glitch, no real cross"

In the future this same logic sits behind the web dashboard's Approve/Reject
buttons (see FEATURES.md, Phase 2).
"""
import argparse

from . import config, db, challan
from .logger import setup, get

log = get("REVIEW")


def list_pending():
    pending = db.by_status(config.STATUS_PENDING)
    if not pending:
        log.info("Review queue is empty — nothing pending. ✅")
        return
    log.info("%d violation(s) PENDING REVIEW:", len(pending))
    for v in pending:
        print("-" * 72)
        print(f"  id #{v['id']}  |  {v['vehicle_class']}  |  plate: "
              f"{v['plate_text'] or 'UNREADABLE'}")
        print(f"  type   : {v['violation_type']}  ({v['violation_code']})")
        print(f"  where  : {v['location']}   frame {v['frame_no']}  "
              f"track_age={v['track_age']}")
        print(f"  image  : {v['evidence_image']}")
        print(f"  clip   : {v['evidence_clip']}")
    print("-" * 72)
    print("Approve:  .venv/bin/python -m src.review approve <id> --note '...'")
    print("Reject :  .venv/bin/python -m src.review reject  <id> --note '...'")


def approve(challan_id, reviewer, note):
    v = db.get_violation(challan_id)
    if not v:
        log.error("No violation with id=%s", challan_id); return
    if v["status"] != config.STATUS_PENDING:
        log.warning("id=%s is already '%s' — not re-processing", challan_id, v["status"])
        return
    log.info("APPROVING id=%s -> generating e-challan", challan_id)
    pdf = challan.generate(challan_id, {
        "vehicle_class":  v["vehicle_class"],
        "plate_text":     v["plate_text"],
        "violation_type": v["violation_type"],
        "violation_code": v["violation_code"],
        "location":       v["location"],
        "evidence_image": v["evidence_image"],
    })
    db.set_challan_pdf(challan_id, pdf)
    db.set_review(challan_id, config.STATUS_APPROVED, reviewer, note)
    log.info("e-Challan issued -> %s", pdf)
    log.info("Complaint #%s is now %s. (Next step in real system: send SMS via "
             "VAHAN lookup — simulated.)", challan_id, config.STATUS_APPROVED)


def reject(challan_id, reviewer, note):
    v = db.get_violation(challan_id)
    if not v:
        log.error("No violation with id=%s", challan_id); return
    db.set_review(challan_id, config.STATUS_REJECTED, reviewer, note)
    log.info("Violation #%s marked REJECTED (false positive). No fine issued.",
             challan_id)


def main():
    setup()
    ap = argparse.ArgumentParser(description="Human review of queued violations")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list", help="list pending violations (default)")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} a violation by id")
        p.add_argument("id", type=int)
        p.add_argument("--reviewer", default=config.__dict__.get("REVIEWER", "officer"))
        p.add_argument("--note", default="")

    args = ap.parse_args()
    db.init_db()

    if args.cmd == "approve":
        approve(args.id, args.reviewer, args.note)
    elif args.cmd == "reject":
        reject(args.id, args.reviewer, args.note)
    else:
        list_pending()


if __name__ == "__main__":
    main()
