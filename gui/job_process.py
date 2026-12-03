"""Durable GUI job boundary: owns its lease before loading the neural model."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

from PySide6.QtCore import QLockFile

from .session import atomic_write_json


def job_paths(session_path: Path) -> tuple[Path, Path]:
    return (session_path.with_suffix(".render.lock"), session_path.with_suffix(".render.json"))


def try_job_lock(session_path: Path) -> QLockFile | None:
    lock_path, _ = job_paths(session_path)
    lock = QLockFile(str(lock_path))
    lock.setStaleLockTime(0)  # A long render is not stale; Qt checks the process.
    if not lock.tryLock(0):
        return None
    return lock


def job_is_running(session_path: Path) -> bool:
    lock = try_job_lock(session_path)
    if lock is None:
        return True
    lock.unlock()
    return False


def read_receipt(session_path: Path, token: str) -> dict:
    _, receipt_path = job_paths(session_path)
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("token") == token else {}


class _Tee(io.TextIOBase):
    """Keep the job's log usable after a crashed GUI closes its QProcess pipe."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        if self.stream is not None:
            try:
                self.stream.write(text)
                self.stream.flush()
            except (BrokenPipeError, OSError):
                # Prevent Python's final flush of the original stdout object
                # from failing after its GUI reader has disappeared.
                try:
                    with open(os.devnull, "w") as sink:
                        os.dup2(sink.fileno(), self.stream.fileno())
                except (OSError, io.UnsupportedOperation):
                    pass
                self.stream = None
        return len(text)

    def flush(self):
        if not self.log.closed:
            self.log.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing inference script")
    lock_path, receipt_path = job_paths(args.session)
    lock = QLockFile(str(lock_path))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        print("A previous queue render is still running. Wait for it to finish.", file=sys.stderr)
        return 75
    try:
        # A late child from a crashed GUI must not start a superseded attempt.
        saved = json.loads(args.session.read_text(encoding="utf-8"))
        active = saved.get("active_job") or {}
        if active.get("token") != args.token:
            print("This queue attempt was superseded; no model was loaded.", file=sys.stderr)
            return 75
        log_path = args.session.with_suffix(".render.log")
        receipt = dict(token=args.token, source=active["source"],
                       status="running", log=str(log_path))
        atomic_write_json(receipt_path, receipt)
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            stdout, stderr, original_argv = sys.stdout, sys.stderr, sys.argv
            sys.stdout, sys.stderr = _Tee(stdout, log), _Tee(stderr, log)
            sys.argv = command
            code = 0
            try:
                runpy.run_path(command[0], run_name="__main__")
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                if isinstance(exc.code, str):
                    print(exc.code, file=sys.stderr)
            except BaseException:
                traceback.print_exc()
                code = 1
            finally:
                sys.stdout, sys.stderr, sys.argv = stdout, stderr, original_argv
        receipt.update(status="done" if code == 0 else "failed", exit_code=code)
        atomic_write_json(receipt_path, receipt)
        return code
    finally:
        lock.unlock()


if __name__ == "__main__":
    sys.exit(main())
