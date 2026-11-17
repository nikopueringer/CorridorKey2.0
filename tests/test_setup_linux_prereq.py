from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


def test_linux_setup_rejects_missing_compiler_before_uv_install(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python3").symlink_to(sys.executable)
    (bindir / "dirname").symlink_to("/usr/bin/dirname")
    marker = tmp_path / "uv-called"
    _executable(bindir / "uv", f"#!/bin/sh\nprintf called > {marker}\nexit 99\n")
    _executable(bindir / "ffmpeg", "#!/bin/sh\nexit 0\n")
    env = {"PATH": str(bindir), "HOME": str(tmp_path)}
    env.pop("CXX", None)

    result = subprocess.run(
        ["/bin/bash", str(ROOT / "scripts/setup_linux.sh")],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=10,
    )

    assert result.returncode != 0
    assert "C++17 compiler 'c++' not found" in result.stderr
    assert not marker.exists(), "setup started uv before validating its compiler"


def test_opendrt_compiler_check_honors_custom_cxx_path(tmp_path):
    compiler = tmp_path / "my-cxx"
    args_file = tmp_path / "compiler-args.txt"
    _executable(
        compiler,
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > {args_file}\n"
        "while IFS= read -r line; do :; done\n"
        "exit 0\n",
    )
    env = dict(os.environ, CXX=str(compiler))

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_opendrt.py"), "--check-compiler"],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert str(compiler) in result.stdout
    args = args_file.read_text().splitlines()
    assert "-std=c++17" in args
    assert "-fsyntax-only" in args
