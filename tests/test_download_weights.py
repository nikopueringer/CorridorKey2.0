"""scripts/download_weights.py's fork models: fetched only when missing, kept only when they match models.json.
No network: hf_hub_download is replaced by a fake that writes the file."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from corridorkey_respill import weights as W

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_weights", ROOT / "scripts" / "download_weights.py")
DW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DW)


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("CORRIDORKEY_CACHE_DIR", str(tmp_path / "cache"))
    good = tmp_path / "good.safetensors"
    save_file({"refiner.final.weight": torch.zeros(2, 2)}, str(good),
              metadata={"format": W.FORMAT, "format_version": W.FORMAT_VERSION, "arch": "gf", "size": "1024",
                        "head": W.HEADS["gf"], "refiner": "null"})
    target = tmp_path / "weights" / "gf-1024.safetensors"
    other = tmp_path / "weights" / "gf-2048.safetensors"
    (tmp_path / "models.json").write_text(json.dumps({"models": [
        {"id": "gf-1024", "arch": "gf", "size": 1024, "file": str(target), "sha256": W.sha256_file(good)},
        {"id": "gf-2048", "arch": "gf", "size": 1024, "file": str(other), "sha256": W.sha256_file(good)}]}))
    calls = []

    def fake_download(source):
        def hf_hub_download(repo, filename, local_dir, force_download=False):
            calls.append((repo, filename, force_download))
            if source == "no access" and filename == "gf-1024.safetensors":
                raise OSError("401 Client Error: Unauthorized\nmore detail")
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            data = bytearray(good.read_bytes())
            if source == "damaged":
                data[-1] ^= 0xFF
            (Path(local_dir) / filename).write_bytes(bytes(data))
            return str(Path(local_dir) / filename)
        monkeypatch.setattr(DW, "hf_hub_download", hf_hub_download)
    return tmp_path, target, calls, fake_download


def test_missing_model_is_downloaded_and_checked(setup):
    root, target, calls, fake = setup
    fake("good")
    assert DW.download_fork_models(root, ["gf-1024"]) == []
    assert calls == [("davvoj/CorridorKeyDespill-gf-1024", "gf-1024.safetensors", False)] and target.is_file()
    DW.download_fork_models(root, ["gf-1024"])          # present and matching: not fetched again
    assert len(calls) == 1


def test_damaged_download_is_deleted_and_reported(setup):
    root, target, calls, fake = setup
    fake("damaged")
    failed = DW.download_fork_models(root, ["gf-1024"])
    assert len(failed) == 1 and "does not match models.json" in failed[0] and not target.exists()


def test_truncated_local_file_is_fetched_again(setup):
    root, target, calls, fake = setup
    target.parent.mkdir(parents=True)
    target.write_bytes(b"half a file")                  # an interrupted copy or unzip
    fake("good")
    assert DW.download_fork_models(root, ["gf-1024"]) == []
    assert calls[-1][2] is True and W.sha256_file(target) == json.loads(
        (root / "models.json").read_text())["models"][0]["sha256"]


def test_one_failed_model_does_not_stop_the_others(setup):
    root, target, calls, fake = setup
    fake("no access")
    failed = DW.download_fork_models(root, None)
    assert len(failed) == 1 and failed[0].startswith("gf-1024:") and "401" in failed[0] and "\n" not in failed[0]
    assert (root / "weights" / "gf-2048.safetensors").is_file()


def test_unknown_id_is_refused(setup):
    root, _target, calls, fake = setup
    fake("good")
    with pytest.raises(SystemExit, match="unknown model id"):
        DW.download_fork_models(root, ["ck2-4096"])
    assert calls == []
