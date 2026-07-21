"""
EDGE BRAIN — a tiny, fully-LOCAL rule engine for violation narration.

Why: the cloud VLM (Gemini) is accurate but needs the network and hits free-tier
rate/'429' limits. For an EDGE-ONLY deployment (Jetson / no internet / no quota),
this module produces the plain-English "AI analysis" locally, instantly, and for
free — from the STRUCTURED facts the edge pipeline already computed (violation
type, vehicle class, plate, track age, location).

It is a compact rule + template generator — deterministic, NOT a language
model (no weights, no inference). No model download, no
GPU, no AVX2 — runs on any CPU in microseconds. It is NOT a language model:
no weights, no inference, just deterministic rules + templates.
"""
from . import config

# Per-violation knowledge: a human title, a description template, and the default
# severity. {veh}=vehicle class, {plate}=plate phrase, {loc}=location phrase.
_RULES = {
    "WRONG_SIDE_DRIVING": (
        "Wrong-side driving", "high",
        "A {veh} is travelling against the lawful flow of traffic{loc} — driving "
        "on the wrong side of the road{plate}. This forces oncoming vehicles to "
        "brake or swerve and is a serious, fine-able offence."),
    "RED_LIGHT_LINE_CROSS": (
        "Stop-line / signal crossing", "medium",
        "A {veh} crossed the stop line{loc}{plate}. If the signal was red this is "
        "a red-light violation; a reviewer should confirm the signal state."),
    "RED_LIGHT_JUMP": (
        "Red-light jump", "high",
        "A {veh} entered the junction against a red signal{loc}{plate} — a "
        "red-light jump."),
    "SUDDEN_STOP": (
        "Sudden stop", "medium",
        "A {veh} came to an abrupt, unexpected stop{loc}{plate}, a rear-end "
        "collision risk for following traffic. May indicate a stalled vehicle or "
        "an evasive manoeuvre — worth a reviewer's look."),
    "STALLED_VEHICLE": (
        "Stalled vehicle", "medium",
        "A {veh} has remained stationary in the carriageway{loc}{plate}, "
        "obstructing traffic."),
    "NO_HELMET": (
        "No helmet", "high",
        "A rider on a {veh} appears to be without a helmet{loc}{plate}, a "
        "safety-gear violation."),
    "TRIPLE_RIDING": (
        "Triple riding", "high",
        "A {veh} appears to be carrying three or more riders{loc}{plate}, "
        "exceeding the legal pillion limit."),
    "ILLEGAL_PARKING": (
        "Illegal parking", "low",
        "A {veh} is parked/stopped in a no-stopping area{loc}{plate}."),
    "OVERSPEEDING": (
        "Overspeeding", "high",
        "A {veh} was travelling above the posted speed limit{loc}{plate}."),
    "POSSIBLE_COLLISION": (
        "Possible collision", "high",
        "Two vehicles came into very close proximity{loc}{plate}, indicating a "
        "possible collision or near-miss."),
    "RASH_DRIVING": (
        "Rash driving", "high",
        "A {veh} is being driven erratically{loc}{plate} — rash/negligent driving."),
    "CARGO_SPILL": (
        "Cargo spill", "medium",
        "A {veh} appears to have spilled cargo onto the road{loc}{plate}, a hazard "
        "to other users."),
}
_DEFAULT = ("Traffic violation", "medium",
            "A {veh} was flagged for a possible traffic violation{loc}{plate}.")


def _plate_phrase(plate):
    if plate and str(plate).strip():
        return f" (number plate {plate})"
    return " (number plate not readable in this footage)"


def _loc_phrase(loc):
    if loc and loc.lower() not in ("", "unknown location"):
        return f" at {loc}"
    return ""


def narrate(violation_type, vehicle_class=None, plate=None, location=None,
            track_age=None):
    """Return a local edge analysis for a violation.

    Returns a dict shaped like the VLM verdict so it's a drop-in replacement:
      {is_issue, issue_type, severity, narration, confidence, title, source}
    """
    vt = (violation_type or "").upper()
    title, severity, template = _RULES.get(vt, _DEFAULT)
    veh = vehicle_class if vehicle_class and vehicle_class != "(vlm)" else "vehicle"
    narration = template.format(
        veh=veh, plate=_plate_phrase(plate), loc=_loc_phrase(location))
    # A stable, honest confidence: higher when we have a plate + a decent track.
    conf = 0.6
    if plate:
        conf += 0.2
    if track_age and track_age >= getattr(config, "MIN_TRACK_AGE_FRAMES", 3):
        conf += 0.1
    return {
        "is_issue": True,
        "issue_type": vt.lower(),
        "severity": severity,
        "title": title,
        "narration": narration,
        "confidence": round(min(conf, 0.95), 2),
        "source": "edge-rules",
    }


def available():
    """Edge brain is always available (no key, no network)."""
    return True


# ── Location resolver ────────────────────────────────────────────────────────
# The location must ALWAYS be filled — never left "Unknown location" for a human
# to type in. The state is derivable for free from the number plate's RTO state
# code (the first two letters), so any violation with a readable plate gets at
# least its state automatically; the VLM adds the city when available.
_STATE_CODES = {
    "AP": "Andhra Pradesh", "TS": "Telangana", "TG": "Telangana",
    "KA": "Karnataka", "TN": "Tamil Nadu", "KL": "Kerala", "MH": "Maharashtra",
    "GA": "Goa", "DL": "Delhi", "GJ": "Gujarat", "RJ": "Rajasthan",
    "UP": "Uttar Pradesh", "MP": "Madhya Pradesh", "WB": "West Bengal",
    "HR": "Haryana", "PB": "Punjab", "BR": "Bihar", "OD": "Odisha", "OR": "Odisha",
    "TR": "Tripura", "AS": "Assam", "CG": "Chhattisgarh", "JH": "Jharkhand",
    "UK": "Uttarakhand", "HP": "Himachal Pradesh", "JK": "Jammu & Kashmir",
    "CH": "Chandigarh", "PY": "Puducherry", "MN": "Manipur", "ML": "Meghalaya",
    "MZ": "Mizoram", "NL": "Nagaland", "SK": "Sikkim", "AR": "Arunachal Pradesh",
    "AN": "Andaman & Nicobar", "DN": "Dadra & Nagar Haveli", "LD": "Lakshadweep",
    "LA": "Ladakh",
}


# District-level RTO codes (first 4 chars, e.g. AP27) -> "City, State". Lets the
# location come out city-precise (e.g. AP27 = Kandukur/Prakasam) instead of just
# the state. Extend as needed; falls back to state-only when a code isn't listed.
_RTO_DISTRICTS = {
    "AP27": "Kandukur, Andhra Pradesh",     # Prakasam district (Kandukur RTO)
    "AP07": "Prakasam, Andhra Pradesh",
    "AP09": "Hyderabad, Telangana",
    "AP10": "Hyderabad, Telangana",   # old Hyderabad series
    "AP31": "Visakhapatnam, Andhra Pradesh",
    "AP39": "Visakhapatnam, Andhra Pradesh",
    "AP16": "Vijayawada, Andhra Pradesh",   # Krishna district
    "TS08": "Hyderabad, Telangana",
    "TS09": "Hyderabad, Telangana",
    "TS07": "Hyderabad, Telangana",
    "KA05": "Bengaluru, Karnataka",
}


def state_from_plate(plate):
    """Return the state name from a plate's RTO code (first 2 letters), or None."""
    if not plate or len(plate) < 2:
        return None
    return _STATE_CODES.get(plate[:2].upper())


def district_from_plate(plate):
    """Return 'City, State' from the plate's 4-char RTO district code, or None."""
    if not plate or len(plate) < 4:
        return None
    return _RTO_DISTRICTS.get(plate[:4].upper())


def resolve_location(vlm_location=None, plate=None, default=None):
    """Best-available location, so it's ALWAYS mentioned. Priority:
       1. VLM-detected "City, State" (most specific), if it isn't the Unknown default;
       2. the STATE derived from the plate's RTO code;
       3. the configured default camera location.
    """
    from . import config
    if vlm_location and vlm_location.strip().lower() != "unknown location":
        return vlm_location
    # city-precise from the RTO district code, else state-only, else default
    return (district_from_plate(plate) or state_from_plate(plate)
            or default or getattr(config, "LOCATION_NAME", "Unknown location"))
