#!/usr/bin/env bash
# Export committed source plus a tested native OFX bundle. No models or venv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo "Build the Linux release on Linux x86-64." >&2; exit 1;
}
[[ $# -le 1 ]] || { echo "Usage: $0 [release-label]" >&2; exit 2; }
LABEL="${1:-$(git -C "$ROOT" rev-parse --short HEAD)}"
[[ "$LABEL" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo "Invalid release label" >&2; exit 2; }
DIST="$ROOT/dist/linux-$LABEL"
[[ ! -e "$DIST" ]] || { echo "Release directory already exists: $DIST" >&2; exit 1; }
SDK="${OFX_INCLUDE_DIR:-/opt/resolve/Developer/OpenFX/OpenFX-1.4/include}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/corridorkey-linux.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SOURCE="$WORK/CorridorKeyLinux-$LABEL"
mkdir -p "$SOURCE" "$WORK/release"
git -C "$ROOT" archive HEAD | tar -xf - -C "$SOURCE"
git -C "$ROOT" rev-parse HEAD > "$SOURCE/SOURCE_COMMIT.txt"
cmake -S "$SOURCE/ofx" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DOFX_INCLUDE_DIR="$SDK"
cmake --build "$WORK/build" --parallel
ctest --test-dir "$WORK/build" --output-on-failure
tar -czf "$WORK/release/CorridorKeyLinux-source-$LABEL.tar.gz" -C "$WORK" "CorridorKeyLinux-$LABEL"
tar -czf "$WORK/release/CorridorKeyLinux-ofx-x86_64-$LABEL.tar.gz" -C "$WORK/build" CorridorKeyLinux.ofx.bundle
cp "$SOURCE/SOURCE_COMMIT.txt" "$WORK/release/"
(cd "$WORK/release" && sha256sum ./*.tar.gz > SHA256SUMS)
mkdir -p "$(dirname "$DIST")"
mv "$WORK/release" "$DIST"
echo "Release artifacts: $DIST"
