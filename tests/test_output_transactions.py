import concurrent.futures
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from corridorkey.outputs import (
    GENERATIONS_DIR, OWNER_FILE, OutputTransaction, output_metadata, read_outputs,
    source_identity, validate_destination,
)
from corridorkey.video_io import ExrSequenceWriter
from gui.clips import Clip, output_dir_for


def render(root, source, *, count=1, key="fg", value=.2, fps=25, profile="linear_rec709"):
    tx = OutputTransaction(root, source, "shot")
    folder = tx.stage / f"shot_{key}_exr"
    writer = ExrSequenceWriter(folder, fps, (2, 2), channels=3, dtype="float")
    writer.write_many(np.full((count, 2, 2, 3), value, np.float32))
    writer.release()
    tx.commit({"native_fps": fps, "outputs": {
        key: {"path": folder.name, "profile": profile, "native_fps": fps, "start_frame": 7}
    }}, count)
    return read_outputs(root, source, "shot")


def test_shorter_rerender_publishes_only_new_frames_as_ordinary_flat_directory(tmp_path):
    source = tmp_path / "shot.mov"
    root = tmp_path / "out"
    old = render(root, source, count=3)
    new = render(root, source, count=1, value=.9)
    assert old["fg"] == new["fg"] == root / "shot_fg_exr"
    assert old.entries["fg"]["revision"] != new.entries["fg"]["revision"]
    files = list(new["fg"].glob("*.exr"))
    assert len(files) == 1
    np.testing.assert_allclose(cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED), .9)
    assert new.entries["fg"]["frame_count"] == 1
    public = root / "shot_fg_exr"
    assert public.is_dir() and not public.is_symlink()
    assert len(list(public.glob("*.exr"))) == 1
    assert not (root / "renders").exists()
    assert not (root / GENERATIONS_DIR).exists()
    assert not (root / ".staging").exists()


def test_abort_and_partial_multi_output_do_not_replace_committed_outputs(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    before = render(root, source)
    manifest = (root / "shot_color.json").read_bytes()
    tx = OutputTransaction(root, source, "shot")
    (tx.stage / "shot_alpha_exr").mkdir()
    (tx.stage / "shot_alpha_exr/frame_000000.exr").write_bytes(b"new")
    with pytest.raises(RuntimeError, match="Missing or empty"):
        tx.commit({"outputs": {
            "alpha": {"path": "shot_alpha_exr"},
            "cutout": {"path": "shot_cutout_exr"},
        }}, 1)
    assert read_outputs(root, source, "shot") == before
    assert (root / "shot_color.json").read_bytes() == manifest
    tx.abort()
    assert not tx.stage.exists()


def test_subset_and_snapshot_preserve_previous_profile_fps_and_source_offset(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    first = render(root, source, key="cutout", fps=25, profile="apple_log2_awg2")
    render(root, source, key="alpha", fps=50, profile="matte")
    new = read_outputs(root, source, "shot")
    assert new["cutout"] == first["cutout"]
    assert new.entries["cutout"]["native_fps"] == 25
    assert new.entries["cutout"]["start_frame"] == 7
    render(root, source, key="cutout", fps=50, profile="linear_rec709")
    # A viewer may hold the old paths while another render is committed.
    _, entries = output_metadata("shot", first, root)
    assert entries["cutout"]["profile"] == "apple_log2_awg2"
    assert entries["cutout"]["native_fps"] == 25


def test_concurrent_subset_publication_keeps_every_output(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(render, root, source, key=key) for key in ("alpha", "fg")]
        for result in results:
            result.result(timeout=5)
    assert set(read_outputs(root, source, "shot")) == {"alpha", "fg"}


def test_failed_manifest_replace_restores_previous_flat_pixels(tmp_path, monkeypatch):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    old = render(root, source)
    original = outputs.atomic_json
    def fail(path, payload):
        if path.name == "shot_color.json":
            raise OSError("synthetic disk full")
        return original(path, payload)
    monkeypatch.setattr(outputs, "atomic_json", fail)
    with pytest.raises(OSError, match="disk full"):
        render(root, source, value=.9)
    assert read_outputs(root, source, "shot") == old
    assert (root / "shot_fg_exr").resolve() == old["fg"].resolve()
    np.testing.assert_allclose(cv2.imread(str(next(old["fg"].glob("*.exr"))), cv2.IMREAD_UNCHANGED), .2)
    assert not (root / ".staging").exists()


@pytest.mark.parametrize("bad_path", ["../outside.exr", "/tmp/outside.exr", ".staging/uncommitted"])
def test_unsafe_or_uncommitted_manifest_paths_are_not_discovered(tmp_path, bad_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    render(root, source)
    path = root / "shot_color.json"
    data = json.loads(path.read_text())
    data["outputs"]["fg"]["path"] = bad_path
    path.write_text(json.dumps(data))
    (root / "shot_fg.mp4").write_bytes(b"uncommitted newer file")
    assert read_outputs(root, source, "shot") == {}
    path.write_text("malformed json")
    assert read_outputs(root, source, "shot") == {}


def test_manifest_symlink_cannot_escape_output_root(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    render(root, source)
    outside = tmp_path / "outside.exr"
    outside.write_bytes(b"private")
    (root / "shot_escaped.mov").symlink_to(outside)
    path = root / "shot_color.json"
    data = json.loads(path.read_text())
    data["outputs"]["fg"]["path"] = "shot_escaped.mov"
    path.write_text(json.dumps(data))
    assert read_outputs(root, source, "shot") == {}


def test_source_identity_distinguishes_names_and_preserves_alias_identity(tmp_path):
    paths = [tmp_path / "a/shot.mov", tmp_path / "b/shot.mov", tmp_path / "a/shot.mp4"]
    clips = [Clip(p, p, False) for p in paths]
    destinations = [output_dir_for(c, str(tmp_path / "shared")) for c in clips]
    assert len(set(destinations)) == 3
    assert list(reversed(destinations)) == [output_dir_for(c, str(tmp_path / "shared")) for c in reversed(clips)]
    assert output_dir_for(clips[0]) != output_dir_for(clips[2])
    paths[0].parent.mkdir()
    paths[0].touch()
    alias = tmp_path / "alias.mov"
    alias.symlink_to(paths[0])
    assert source_identity(alias) == source_identity(paths[0])
    tx = OutputTransaction(destinations[0], paths[0], "shot")
    with pytest.raises(ValueError, match="another source"):
        OutputTransaction(destinations[0], paths[1], "shot")
    tx.abort()


def test_legacy_output_remains_readable_but_is_not_claimed_for_writing(tmp_path):
    source = tmp_path / "shot.mov"
    root = tmp_path / "legacy"
    root.mkdir()
    path = root / "shot_fg.mp4"
    path.write_bytes(b"old video")
    assert read_outputs(root, source, "shot")["fg"] == path
    with pytest.raises(ValueError, match="unowned results"):
        validate_destination(root, source)
    assert not (root / OWNER_FILE).exists()


def test_format_change_replaces_owned_directory_with_ordinary_video(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    old = render(root, source)
    tx = OutputTransaction(root, source, "shot")
    (tx.stage / "shot_fg.mov").write_bytes(b"new video")
    tx.commit({"outputs": {"fg": {"path": "shot_fg.mov"}}}, 1)
    assert (root / "shot_fg.mov").read_bytes() == b"new video"
    assert not (root / "shot_fg.mov").is_symlink()
    assert (root / "shot_fg.mov").stat().st_nlink == 1
    assert not old["fg"].exists()
    assert not (root / ".staging").exists()


def test_flat_publication_never_overwrites_unrecognized_user_file(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    tx = OutputTransaction(root, source, "shot")
    (root / "shot_fg.mov").write_bytes(b"user file")
    (tx.stage / "shot_fg.mov").write_bytes(b"render")
    with pytest.raises(FileExistsError, match="Keeping existing user file"):
        tx.commit({"outputs": {"fg": {"path": "shot_fg.mov"}}}, 1)
    assert not tx.committed
    assert (root / "shot_fg.mov").read_bytes() == b"user file"
    assert not read_outputs(root, source, "shot")
    tx.abort()


@pytest.mark.parametrize("prefix", ["renders", GENERATIONS_DIR])
def test_existing_generations_remain_readable_and_alias_becomes_real_directory(tmp_path, prefix):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    render(root, source)
    # Simulate an existing schema-2 generation and its optional convenience link.
    generation = root / prefix / "previous"
    generation.mkdir(parents=True)
    (root / "shot_fg_exr").rename(generation / "shot_fg_exr")
    public = root / "shot_fg_exr"
    public.symlink_to(f"{prefix}/previous/shot_fg_exr", target_is_directory=True)
    manifest = root / "shot_color.json"
    data = json.loads(manifest.read_text())
    data["schema_version"] = 2
    data["outputs"]["fg"].update(path=f"{prefix}/previous/shot_fg_exr", public_path=public.name)
    manifest.write_text(json.dumps(data))
    old = read_outputs(root, source, "shot")
    assert old["fg"].is_dir()
    render(root, source, key="alpha")
    assert read_outputs(root, source, "shot")["fg"] == old["fg"]
    new = render(root, source, key="fg", value=.9)
    assert new["fg"] == public and not public.is_symlink()
    assert old["fg"].exists()  # Do not delete historical generations behind users' backs.


def _stage_videos(root, source, value):
    tx = OutputTransaction(root, source, "shot")
    entries = {}
    for key in ("alpha", "fg"):
        name = f"shot_{key}.mov"
        (tx.stage / name).write_bytes(value)
        entries[key] = {"path": name}
    return tx, {"outputs": entries}


@pytest.mark.parametrize("crash_after", [1, 2, 3, 4, 5])
def test_process_crash_after_each_publication_rename_recovers_consistently(tmp_path, crash_after):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    first, manifest = _stage_videos(root, source, b"previous")
    first.commit(manifest, 1)
    # Spawn a fresh interpreter: forking after Qt/Torch threads have run can
    # inherit locked library state and deadlock the crash-injection child.
    script = textwrap.dedent("""
        import os
        import sys
        from pathlib import Path
        import corridorkey.outputs as outputs
        root, source = Path(sys.argv[1]), Path(sys.argv[2])
        crash_after = int(sys.argv[3])
        tx = outputs.OutputTransaction(root, source, "shot")
        entries = {}
        for key in ("alpha", "fg"):
            name = f"shot_{key}.mov"
            (tx.stage / name).write_bytes(b"replacement")
            entries[key] = {"path": name}
        real_replace = outputs.os.replace
        counter = 0
        def replace(src, dest):
            global counter
            real_replace(src, dest)
            target = Path(dest)
            if target.parent == root or target.parent == tx.stage / ".previous":
                counter += 1
                if counter == crash_after:
                    os._exit(73)
        outputs.os.replace = replace
        tx.commit({"outputs": entries}, 1)
        os._exit(74)
    """)
    crashed = subprocess.run([sys.executable, "-c", script, str(root), str(source), str(crash_after)],
                             cwd=Path(outputs.__file__).parent.parent, timeout=10)
    assert crashed.returncode == 73
    for _ in range(2):  # Recovery remains idempotent.
        snapshot = read_outputs(root, source, "shot")
        expected = b"replacement" if crash_after == 5 else b"previous"
        assert {path.read_bytes() for path in snapshot.values()} == {expected}
        assert len(snapshot) == 2
    assert not (root / ".staging").exists()
    assert not any(path.is_symlink() for path in root.iterdir())


def test_failed_rollback_keeps_backups_until_abort_can_recover(tmp_path, monkeypatch):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    first, manifest = _stage_videos(root, source, b"previous")
    first.commit(manifest, 1)
    tx, manifest = _stage_videos(root, source, b"replacement")
    real_replace = outputs.os.replace
    def fail(src, dest):
        if Path(dest) == root / "shot_color.json" or Path(dest) == tx.stage / "shot_fg.mov":
            raise OSError("synthetic interruption")
        return real_replace(src, dest)
    with monkeypatch.context() as patch:
        patch.setattr(outputs.os, "replace", fail)
        with pytest.raises(OSError):
            tx.commit(manifest, 1)
        with pytest.raises(OSError):
            tx.abort()
        assert (tx.stage / ".previous/shot_fg.mov").read_bytes() == b"previous"
    tx.abort()
    assert {path.read_bytes() for path in read_outputs(root, source, "shot").values()} == {b"previous"}


def test_next_commit_cannot_replace_marker_until_previous_cleanup_succeeds(tmp_path, monkeypatch):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    first, manifest = _stage_videos(root, source, b"first")
    second, second_manifest = _stage_videos(root, source, b"second")
    real_discard = outputs._discard_stage
    def fail(stage):
        if stage == first.stage:
            raise OSError("synthetic busy backup")
        real_discard(stage)
    with monkeypatch.context() as patch:
        patch.setattr(outputs, "_discard_stage", fail)
        first.commit(manifest, 1)
        assert first.committed
        with pytest.raises(OSError, match="busy backup"):
            second.commit(second_manifest, 1)
        assert json.loads((root / "shot_color.json").read_text())["transaction"] == first.token
    second.commit(second_manifest, 1)
    assert {path.read_bytes() for path in read_outputs(root, source, "shot").values()} == {b"second"}
    assert not (root / ".staging").exists()


def test_malformed_journal_fails_closed_without_removing_user_files(tmp_path):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    tx, _ = _stage_videos(root, source, b"new")
    external = tmp_path / "important.mov"
    external.write_bytes(b"keep")
    outputs.atomic_json(tx.stage / outputs.JOURNAL_FILE, {
        "transaction": tx.token, "clip": "shot", "source": tx.source["id"],
        "items": [{"name": "../important.mov", "old": False, "install": True}],
    })
    with pytest.raises(ValueError, match="Invalid flat"):
        tx.abort()
    assert external.read_bytes() == b"keep" and tx.stage.exists()


def test_revisions_reject_stale_pixels_but_preserve_untouched_outputs(tmp_path):
    from corridorkey.outputs import StaleOutputError, validate_output_revision
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    first = render(root, source)
    revision = first.entries["fg"]["revision"]
    render(root, source, key="alpha")
    validate_output_revision(root, "shot", "fg", revision)
    render(root, source, key="fg")
    with pytest.raises(StaleOutputError):
        validate_output_revision(root, "shot", "fg", revision)


def test_gui_window_controls_cannot_leave_gaps(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QSettings
    import gui.settings_panel as settings_module
    app = QApplication.instance() or QApplication([])
    store = QSettings(str(tmp_path / "isolated.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_module, "QSettings", lambda: store)
    panel = settings_module.SettingsPanel()
    try:
        panel.chunk.setValue(2)
        panel.stride.setValue(4)
        assert panel.stride.value() == panel.stride.maximum() == 2
        panel.chunk.setValue(1)
        assert panel.stride.value() == panel.stride.maximum() == 1
    finally:
        panel.close()
        app.processEvents()


def test_read_only_legacy_discovery_does_not_create_locks_or_recover_journals(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "legacy"
    root.mkdir()
    result = root / "shot_fg.mov"
    result.write_bytes(b"legacy")
    stage = root / ".staging/bogus"
    stage.mkdir(parents=True)
    (stage / ".publication.json").write_text("malformed")
    root.chmod(0o555)
    try:
        assert read_outputs(root, source, "shot")["fg"] == result
        assert not (root / ".corridorkey.lock").exists()
        assert stage.exists()
    finally:
        root.chmod(0o755)


def test_foreign_source_discovery_never_executes_recovery(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    tx, _ = _stage_videos(root, source, b"pending")
    (tx.stage / ".publication.json").write_text("malformed")
    assert read_outputs(root, tmp_path / "other.mov", "shot") == {}
    assert tx.stage.exists()


def test_symlinked_backup_directory_is_rejected_before_recovery(tmp_path):
    import corridorkey.outputs as outputs
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    tx, _ = _stage_videos(root, source, b"new")
    outside = tmp_path / "outside"
    outside.mkdir()
    private = outside / "shot_fg.mov"
    private.write_bytes(b"private")
    (tx.stage / ".previous").symlink_to(outside, target_is_directory=True)
    outputs.atomic_json(tx.stage / outputs.JOURNAL_FILE, {
        "transaction": tx.token, "clip": "shot", "source": tx.source["id"],
        "items": [{"name": "shot_fg.mov", "old": True, "install": True}],
    })
    with pytest.raises(ValueError, match="Unsafe.*recovery tree"):
        tx.abort()
    assert private.read_bytes() == b"private"
    assert not (root / "shot_fg.mov").exists()


def test_precommit_stage_from_crashed_process_is_reclaimed_by_free_lease(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    script = textwrap.dedent("""
        import os, sys
        from pathlib import Path
        from corridorkey.outputs import OutputTransaction
        root, source = Path(sys.argv[1]), Path(sys.argv[2])
        tx = OutputTransaction(root, source, "shot")
        output = tx.stage / "shot_fg_exr"
        output.mkdir()
        (output / "frame_000000.exr").write_bytes(b"partial render data")
        print(tx.stage, flush=True)
        os._exit(0)  # Simulate GUI process-group kill before commit/abort.
    """)
    crashed = subprocess.run([sys.executable, "-c", script, str(root), str(source)],
                             cwd=Path(__file__).resolve().parents[1], capture_output=True,
                             text=True, timeout=10, check=True)
    orphan = Path(crashed.stdout.strip())
    assert (orphan / "shot_fg_exr/frame_000000.exr").exists()

    read_outputs(root, source, "shot")

    assert not orphan.exists()
    assert not (root / ".staging").exists()


def test_recovery_preserves_active_leased_stage_and_abort_removes_it(tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    active = OutputTransaction(root, source, "shot")
    partial = active.stage / "shot_fg_exr"
    partial.mkdir()
    (partial / "frame_000000.exr").write_bytes(b"active render")

    read_outputs(root, source, "shot")
    assert active.stage.exists()

    concurrent = OutputTransaction(root, source, "shot")
    assert active.stage.exists()
    active.abort()
    concurrent.abort()
    assert not (root / ".staging").exists()


def test_foreign_source_does_not_recover_an_abandoned_managed_stage(tmp_path):
    source, other, root = tmp_path / "shot.mov", tmp_path / "other.mov", tmp_path / "out"
    active = OutputTransaction(root, source, "shot")
    (active.stage / "partial.bin").write_bytes(b"owned by shot")
    active._release_stage_lease()  # Simulate a process that exited after staging.
    stage = active.stage

    assert read_outputs(root, other, "shot") == {}

    assert stage.exists()
    active.abort()
