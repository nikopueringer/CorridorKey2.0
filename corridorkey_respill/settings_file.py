"""<clip>_settings.txt, the log infer.py writes next to a clip's outputs ("Key: value" lines)."""
from __future__ import annotations


def read_settings(path) -> dict:
    """The file's keys and values; {} if it is missing. Read leniently: a file written on another system (another
    text encoding) still gives its plain-ASCII keys and numbers."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return dict(ln.rstrip("\r\n").split(": ", 1) for ln in f if ": " in ln)
    except OSError:
        return {}
