"""The model registry (models.json at the repository root): adding a checkpoint is a new entry, not new code.

Each entry: id, arch (ck2 | gf), size (the square size it was trained at; null for the stock weights), file
(relative to the repository root), sha256, default (true for the one --arch / --size pick), hint_quality (CK2: the
trust given to each hint mode by default), description.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import weights as W

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = REPO_ROOT / "models.json"
DEFAULT_ARCH = "ck2"
DEFAULT_SIZE = 2048
STOCK_HINT_QUALITY = {"key": 0.5, "first-frame": 0.95, "video": 0.95}   # upstream's --hint_quality default 0.95
RESPILL_HINT_QUALITY = {"key": 0.5, "first-frame": 0.95, "video": 0.75}


@dataclass
class ModelEntry:
    id: str
    arch: str
    size: int | None
    file: Path
    kind: str                         # 'respill' (the fork's format) | 'stock' (upstream's runtime format)
    sha256: str | None = None         # None: not checked (a file passed with --weights)
    default: bool = False
    hint_quality: dict = field(default_factory=dict)
    description: str = ""

    def label(self) -> str:
        size = f", {self.size}" if self.size else ""
        return f"{self.id} ({self.arch}{size})"


def load_registry(path=None) -> list[ModelEntry]:
    path = Path(path or REGISTRY)
    data = json.loads(path.read_text())
    out = []
    for e in data["models"]:
        f = Path(e["file"])
        out.append(ModelEntry(id=e["id"], arch=e["arch"], size=e.get("size"),
                              file=f if f.is_absolute() else REPO_ROOT / f, kind=e.get("kind", "respill"),
                              sha256=e.get("sha256"), default=bool(e.get("default", False)),
                              hint_quality=dict(e.get("hint_quality") or {}), description=e.get("description", "")))
    ids = [e.id for e in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate model ids")
    return out


def entry_from_file(path) -> ModelEntry:
    """--weights FILE: an entry built from the file's own header (its checksum is not checked)."""
    path = Path(path).resolve()
    d = W.describe(path)
    if d["kind"] == "stock":
        return ModelEntry(id=path.stem, arch="ck2", size=None, file=path, kind="stock",
                          hint_quality=dict(STOCK_HINT_QUALITY))
    return ModelEntry(id=path.stem, arch=d["arch"], size=d["size"], file=path, kind="respill",
                      hint_quality=dict(RESPILL_HINT_QUALITY))


def resolve(model: str | None = None, arch: str | None = None, size: int | None = None,
            weights: str | None = None, registry=None) -> ModelEntry:
    if weights is not None:
        if model or arch or size:
            raise ValueError("--weights picks a file directly: do not combine it with --model, --arch or --size")
        return entry_from_file(weights)
    entries = load_registry(registry)
    if model is not None:
        if arch or size:
            raise ValueError("--model picks one registry entry: do not combine it with --arch or --size")
        for e in entries:
            if e.id == model:
                return e
        raise ValueError(f"--model {model!r} is not in models.json; known: {', '.join(e.id for e in entries)}")
    arch = arch or DEFAULT_ARCH
    size = int(size or DEFAULT_SIZE)
    hits = [e for e in entries if e.arch == arch and e.size == size and e.default]
    if not hits:
        sizes = sorted({e.size for e in entries if e.arch == arch and e.default and e.size})
        raise ValueError(f"no {arch} model of size {size}; available: --size {' / '.join(map(str, sizes))}, or "
                         f"--model with one of: {', '.join(e.id for e in entries)}")
    if len(hits) > 1:
        raise ValueError(f"models.json marks {len(hits)} entries as the default for --arch {arch} --size {size}: "
                         f"{', '.join(e.id for e in hits)}")
    return hits[0]


def verify(entry: ModelEntry) -> None:
    """The file exists, has the expected header and checksum."""
    if not entry.file.is_file():
        hint = (f" Run python scripts/download_weights.py --fork_models {entry.id} to fetch it (or, for your own "
                f"training checkpoint, convert it with tools/convert_checkpoint.py)."
                if entry.kind == "respill" else " Run python scripts/download_weights.py.")
        raise W.WeightsError(f"{entry.label()}: weights file {entry.file} not found.{hint}")
    d = W.describe(entry.file)
    if d["kind"] != entry.kind or d["arch"] != entry.arch or (entry.size and d["size"] != entry.size):
        raise W.WeightsError(f"{entry.label()}: {entry.file} holds {d['kind']} {d['arch']} {d['size']}, "
                             f"models.json says {entry.kind} {entry.arch} {entry.size}")
    if entry.sha256:
        got, _cached = W.sha256_cached(entry.file)
        if got != entry.sha256:
            raise W.WeightsError(f"{entry.label()}: checksum mismatch for {entry.file}\n  expected {entry.sha256}"
                                 f"\n  got      {got}")
