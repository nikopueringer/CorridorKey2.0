"""corridorkey_respill: plain progress messages, so a long run never sits silent.

Phase lines ("Loading the model...") start at the left margin; the technical detail of each phase stays indented under
them. Frame counts go out a tenth of the clip at a time, so even a long clip adds only ten lines per pass.
"""

from __future__ import annotations

import sys


def line_by_line() -> None:
    """Send each printed line out at once. Python holds output back in blocks when it goes to a pipe, as in the
    launcher (run_interactive.py reads this script's output to show it): without this, a run's first messages show
    only once the first window is done, and its last ones together at the very end."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)


def phase(text: str) -> None:
    """A plain-language line saying what the run does next."""
    print(text, flush=True)


class FrameCount:
    """Prints "<done>/<total> frames" each time another tenth of the frames is done."""

    def __init__(self, total: int, indent: str = "      "):
        self.total = max(1, int(total))
        self.indent = indent
        self.shown = 0

    def __call__(self, done: int) -> None:
        tenth = min(10, int(done) * 10 // self.total)
        if tenth > self.shown:
            self.shown = tenth
            print(f"{self.indent}{done}/{self.total} frames", flush=True)
