"""tools/convert_checkpoint.py's models.json registration: replacing the default model keeps a default."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_checkpoint", ROOT / "tools" / "convert_checkpoint.py")
CC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CC)


def entry(id_, default, size=2048, arch="ck2"):
    return {"id": id_, "arch": arch, "size": size, "default": default, "file": f"weights/{id_}.safetensors",
            "sha256": "0" * 64}


def defaults(reg):
    return {m["id"]: m["default"] for m in json.loads(reg.read_text())["models"]}


def test_replacing_the_default_keeps_it_the_default(tmp_path):
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"models": [entry("ck2-2048", True), entry("ck2-1024", True, 1024)]}))
    CC.register(entry("ck2-2048", False), reg)                     # re-registered without --default
    assert defaults(reg) == {"ck2-1024": True, "ck2-2048": True}


def test_default_moves_to_the_new_entry(tmp_path):
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"models": [entry("ck2-2048", True)]}))
    CC.register(entry("ck2-2048-new", True), reg)
    assert defaults(reg) == {"ck2-2048": False, "ck2-2048-new": True}
    CC.register(entry("ck2-2048-other", False), reg)               # a new, non-default entry changes nothing
    assert defaults(reg)["ck2-2048-new"] is True
