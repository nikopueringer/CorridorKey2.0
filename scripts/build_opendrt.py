"""Build the pinned OpenDRT CPU adapter for local Linux/macOS preview use."""
from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "75f73562c4b93ea8e9827939a34b4232f169e73816a10261bfe208863b152026"


def require_cxx17() -> str:
    selected = os.environ.get("CXX", "clang++" if sys.platform == "win32" else "c++")
    compiler = shutil.which(selected)
    if not compiler:
        raise SystemExit(
            f"C++17 compiler {selected!r} not found. Install build-essential or set CXX to a compiler path."
        )
    probe = "constexpr int answer = 42; static_assert(answer == 42);\n"
    try:
        result = subprocess.run(
            [compiler, "-std=c++17", "-x", "c++", "-fsyntax-only", "-"],
            input=probe, text=True, capture_output=True, check=False,
        )
    except OSError as exc:
        raise SystemExit(f"Could not run C++17 compiler {selected!r}: {exc}") from exc
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        suffix = f"\n{detail[-1]}" if detail else ""
        raise SystemExit(
            f"Compiler {selected!r} does not accept the required C++17 syntax. "
            f"Install a C++17 compiler or set CXX to one.{suffix}"
        )
    return compiler


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    check_only = args == ["--check-compiler"]
    if args and not check_only:
        raise SystemExit("Usage: build_opendrt.py [--check-compiler]")
    if sys.platform not in ("linux", "darwin", "win32"):
        raise SystemExit("The OpenDRT preview adapter supports Linux, macOS and Windows.")
    compiler = require_cxx17()
    if check_only:
        print(f"C++17 compiler ready: {compiler}")
        return
    source = ROOT / "third_party/opendrt/OpenDRT.dctl"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("OpenDRT source differs from the pinned v1.1.0 reference.")
    build = ROOT / "corridorkey/native/build"
    build.mkdir(parents=True, exist_ok=True)
    machine = platform.machine().lower() or "unknown"
    suffix = "dll" if sys.platform == "win32" else "so"
    target = build / f"opendrt-{sys.platform}-{machine}.{suffix}"
    with tempfile.TemporaryDirectory(prefix="opendrt-", dir=build) as temp:
        output = Path(temp) / target.name
        subprocess.run([
            compiler, "-std=c++17", "-O3", "-ffp-contract=off",
            *(["-fPIC", "-pthread"] if sys.platform != "win32" else []),
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            *(["-mmacosx-version-min=15.0"] if sys.platform == "darwin" else []),
            str(ROOT / "corridorkey/native/opendrt.cpp"), "-o", str(output),
        ], check=True)
        os.replace(output, target)
    print(f"Built OpenDRT v1.1.0: {target}")


if __name__ == "__main__":
    main()
