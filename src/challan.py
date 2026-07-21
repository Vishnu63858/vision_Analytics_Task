"""
Generates the e-challan document for a violation.

In the real product this becomes a government PDF with a payment QR code, sent
over SMS/WhatsApp. Here we generate a simple PDF (or a .txt fallback if the
reportlab library is missing) so you can SEE the output document — complete with
the FINE AMOUNT and the EVIDENCE PHOTO of the offending vehicle.
"""
from datetime import datetime
from . import config

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    _HAVE_PDF = True
except Exception:
    _HAVE_PDF = False


def _fine(info):
    """Resolve the fine amount for this violation (INR)."""
    amt = info.get("fine_amount")
    if amt is None:
        amt = config.fine_for(info.get("violation_type"))
    return int(amt or 0)


def _authority(info):
    """Derive the enforcement authority + pay portal from the violation's actual
    location, so an Andhra Pradesh challan doesn't read 'Goa Traffic Enforcement'.
    Returns (subtitle, pay_line)."""
    loc = (info.get("location") or "").strip()
    # the state is the part after the last comma (e.g. "Visakhapatnam, Andhra Pradesh")
    state = loc.split(",")[-1].strip() if "," in loc else loc
    # map a state name to its transport-dept online-challan portal (simulated)
    portals = {
        "andhra pradesh": "aptransport.org", "telangana": "echallan.tspolice.gov.in",
        "karnataka": "karnatakaone.gov.in", "tamil nadu": "tnesevai.tn.gov.in",
        "maharashtra": "mahatrafficechallan.gov.in", "goa": "goa.gov.in/echallan",
        "kerala": "keralamvd.gov.in", "delhi": "traffic.delhipolice.gov.in",
    }
    portal = portals.get(state.lower(), "echallan.parivahan.gov.in")
    auth = f"{state} Traffic Enforcement (SIMULATED)" if state and state.lower() != "unknown location" \
        else "Traffic Enforcement (SIMULATED)"
    return auth, f"Pay online at {portal} (simulated)"


def generate(challan_id, info):
    """info: dict with vehicle_class, plate_text, violation_type, violation_code,
    location, evidence_image. Returns path to the generated document."""
    config.CHALLAN.mkdir(parents=True, exist_ok=True)
    fine = _fine(info)
    fine_str = f"Rs. {fine:,}/-"
    subtitle, pay_line = _authority(info)

    if _HAVE_PDF:
        path = config.CHALLAN / f"challan_{challan_id:05d}.pdf"
        c = canvas.Canvas(str(path), pagesize=A4)
        w, h = A4

        # ── header band ──────────────────────────────────────────────────
        c.setFillColorRGB(0.06, 0.10, 0.18)
        c.rect(0, h - 3.4 * cm, w, 3.4 * cm, fill=1, stroke=0)
        c.setFillColorRGB(0.42, 0.71, 0.95)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(2 * cm, h - 1.9 * cm, "e-CHALLAN")
        c.setFillColorRGB(0.85, 0.88, 0.95)
        c.setFont("Helvetica", 10)
        c.drawString(2 * cm, h - 2.5 * cm, f"Traffic Violation Penalty Notice  -  {subtitle}")
        c.setFillColorRGB(1, 0.72, 0.3)
        c.setFont("Helvetica-Bold", 9)
        c.drawRightString(w - 2 * cm, h - 1.9 * cm, "PROTOTYPE / NOT A REAL FINE")

        # ── fine amount highlight box ────────────────────────────────────
        box_y = h - 6.4 * cm
        c.setFillColorRGB(0.11, 0.17, 0.11)
        c.setStrokeColorRGB(0.18, 0.80, 0.55)
        c.setLineWidth(1.4)
        c.roundRect(2 * cm, box_y, w - 4 * cm, 2.3 * cm, 8, fill=1, stroke=1)
        c.setFillColorRGB(0.55, 0.63, 0.75)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(2.6 * cm, box_y + 1.55 * cm, "TOTAL FINE PAYABLE")
        c.setFillColorRGB(0.18, 0.90, 0.62)
        c.setFont("Helvetica-Bold", 30)
        c.drawString(2.6 * cm, box_y + 0.5 * cm, fine_str)
        c.setFillColorRGB(0.75, 0.80, 0.88)
        c.setFont("Helvetica", 9)
        c.drawRightString(w - 2.6 * cm, box_y + 1.55 * cm, "Due within 30 days of issue")
        c.drawRightString(w - 2.6 * cm, box_y + 1.0 * cm, pay_line)

        # ── details table ────────────────────────────────────────────────
        c.setFillColorRGB(0.10, 0.12, 0.16)
        y = box_y - 0.9 * cm
        rows = [
            ("Challan No.",   f"GA-DEMO-{challan_id:05d}"),
            ("Issued At",     datetime.now().strftime("%d-%m-%Y %H:%M:%S")),
            ("Location",      info.get("location", "")),
            ("Vehicle Type",  str(info.get("vehicle_class", "")).title()),
            ("Number Plate",  info.get("plate_text") or "UNREADABLE"),
            ("Violation",     str(info.get("violation_type", "")).replace("_", " ").title()),
            ("MVA Code",      info.get("violation_code", "")),
            ("Fine Amount",   fine_str),
            ("Status",        "COMPLAINT RAISED -> routed to RTO/Police (simulated)"),
        ]
        for label, val in rows:
            c.setFillColorRGB(0.35, 0.42, 0.55)
            c.setFont("Helvetica-Bold", 11)
            c.drawString(2 * cm, y, f"{label}:")
            c.setFillColorRGB(0.10, 0.12, 0.16)
            c.setFont("Helvetica-Bold" if label == "Fine Amount" else "Helvetica", 11)
            if label == "Fine Amount":
                c.setFillColorRGB(0.75, 0.30, 0.10)
            c.drawString(6.2 * cm, y, str(val))
            y -= 0.8 * cm

        # ── evidence photo ───────────────────────────────────────────────
        img = info.get("evidence_image")
        c.setFillColorRGB(0.35, 0.42, 0.55)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(2 * cm, y - 0.3 * cm, "Photographic Evidence:")
        drew = False
        if img:
            try:
                reader = ImageReader(img)
                iw, ih = reader.getSize()
                max_w, max_h = 11 * cm, 7.5 * cm
                scale = min(max_w / iw, max_h / ih)
                dw, dh = iw * scale, ih * scale
                # sit the photo directly under its label (clamped to bottom margin)
                ey = max(1.6 * cm, (y - 0.9 * cm) - dh)
                c.setStrokeColorRGB(0.3, 0.35, 0.45)
                c.setLineWidth(1)
                c.rect(2 * cm - 3, ey - 3, dw + 6, dh + 6, fill=0, stroke=1)
                c.drawImage(reader, 2 * cm, ey, width=dw, height=dh)
                drew = True
            except Exception as e:
                c.setFillColorRGB(0.6, 0.2, 0.2)
                c.setFont("Helvetica-Oblique", 9)
                c.drawString(2 * cm, y - 1.0 * cm, f"(evidence image could not be embedded: {e})")
        if not drew and not img:
            c.setFillColorRGB(0.5, 0.5, 0.5)
            c.setFont("Helvetica-Oblique", 9)
            c.drawString(2 * cm, y - 1.0 * cm, "(no evidence image captured)")

        c.setFillColorRGB(0.5, 0.55, 0.62)
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(2 * cm, 1.2 * cm,
                     "This is a prototype document generated by visionAnalytics. It does not constitute a real fine.")
        c.showPage(); c.save()
        return str(path)

    # ---- text fallback ----
    path = config.CHALLAN / f"challan_{challan_id:05d}.txt"
    lines = [
        "e-CHALLAN (PROTOTYPE / NOT A REAL FINE)",
        f"Challan No.   : GA-DEMO-{challan_id:05d}",
        f"Issued At     : {datetime.now():%d-%m-%Y %H:%M:%S}",
        f"Location      : {info.get('location','')}",
        f"Vehicle Type  : {info.get('vehicle_class','')}",
        f"Number Plate  : {info.get('plate_text') or 'UNREADABLE'}",
        f"Violation     : {info.get('violation_type','')}",
        f"MVA Code      : {info.get('violation_code','')}",
        f"Fine Amount   : {fine_str}",
        f"Evidence      : {info.get('evidence_image') or '(none)'}",
        "Status        : COMPLAINT RAISED -> routed to RTO/Police (simulated)",
    ]
    path.write_text("\n".join(lines))
    return str(path)
