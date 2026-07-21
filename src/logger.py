"""
Centralised logging.

Every layer of the app logs through here, so during execution you can SEE
exactly what is happening. Logs go to BOTH:
  * the console (so you watch live), and
  * a rotating file in logs/  (so you can `tail -f logs/app.log` in another
    terminal while the detector runs).

Each layer uses its own named logger so you can tell lines apart at a glance:
    [VISION]  -> the AI / detection pipeline   (the "backend")
    [DB]      -> database reads/writes
    [CHALLAN] -> document generation
    [APP]     -> top-level run orchestration
Levels: DEBUG = fine detail, INFO = milestones, WARNING/ERROR = problems.
"""
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_LOG_DIR = _ROOT / "logs"
_LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = _LOG_DIR / "app.log"

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-8s | %(message)s"
_DATEFMT = "%H:%M:%S"
_configured = False


def setup(level=logging.DEBUG):
    """Call once at program start."""
    global _configured
    if _configured:
        return
    fmt = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)

    fileh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fileh.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(fileh)

    # Quieten very chatty third-party libraries; we want OUR logs to stand out.
    for noisy in ("ultralytics", "PIL", "matplotlib", "easyocr",
                  "httpcore", "httpx", "google_genai", "urllib3", "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
    logging.getLogger("APP").info("Logging initialised -> %s", LOG_FILE)


def get(name):
    return logging.getLogger(name)
