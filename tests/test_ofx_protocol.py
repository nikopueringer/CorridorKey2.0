import os
from pathlib import Path
import socket
import struct

import pytest

from ofx.protocol import (LINEAR, LOW_MEMORY, MAX_FRAMES, MAX_PIXELS, MAX_TOTAL_PIXELS,
                          REQUEST_MAGIC_V3, REQUEST_V3, REQUEST, REQUEST_MAGIC_V1,
                          REQUEST_MAGIC_V2, REQUEST_V1, REQUEST_V2, Request, default_socket,
                          parse_request, private_directory, read_request_header, receive,
                          peer_uid, disconnected)


def test_peer_credentials_and_non_consuming_disconnect_detection():
    a, b = socket.socketpair()
    with a, b:
        assert peer_uid(a) == peer_uid(b) == os.getuid()
        assert not disconnected(b)
        a.sendall(b"frame")
        assert not disconnected(b)
        assert receive(b, 5) == b"frame"
        assert not disconnected(b)
        a.close()
        assert disconnected(b)


def packet(w=16, h=8, channels=4, flags=0, despill=0.5, size=None, scale=1.0, color=0, method=0):
    return REQUEST_V2.pack(REQUEST_MAGIC_V2, w, h, channels, flags, despill,
                           w * h * 16 if size is None else size, scale, color, method)


def packet_v1(w=16, h=8, channels=4, flags=0, despill=0.5, size=None):
    return REQUEST_V1.pack(REQUEST_MAGIC_V1, w, h, channels, flags, despill,
                           w * h * 16 if size is None else size)


def test_v2_header():
    assert REQUEST_V2.size == 44 and REQUEST is REQUEST_V2
    assert REQUEST_MAGIC_V2 == b"CK2REQ02"
    assert parse_request(packet()) == Request(16, 8, False, False, 0.5, 2048, 1.0, "auto", "average")
    got = parse_request(packet(flags=LINEAR | LOW_MEMORY, scale=0.5, color=2, method=1))
    assert got.linear and got.low_memory and got.model_scale == 0.5
    assert (got.color, got.method) == ("blue", "max")
    assert parse_request(packet(color=1, method=2, scale=0.25)).method == "min"
    assert default_socket() == Path(f"/tmp/corridorkey-{os.getuid()}/engine.sock")


def test_v1_header_keeps_old_semantics():
    assert REQUEST_V1.size == 32
    got = parse_request(packet_v1(flags=LINEAR))
    assert got == Request(16, 8, True, True, 0.5, 2048, 1.0, "green", "average")
    assert parse_request(packet_v1()).low_memory


@pytest.mark.parametrize("kwargs", [
    {"w": 0}, {"h": 8193}, {"w": 8193, "h": 1}, {"channels": 3}, {"flags": 4}, {"flags": 3 | 8},
    {"despill": float("nan")}, {"despill": -1}, {"despill": 1.1}, {"size": 1},
    {"scale": 0.24}, {"scale": 1.01}, {"scale": float("nan")}, {"scale": float("inf")},
    {"color": 3}, {"method": 3}])
def test_bad_v2_headers_rejected_before_allocating(kwargs):
    with pytest.raises(ValueError):
        parse_request(packet(**kwargs))


@pytest.mark.parametrize("kwargs", [{"w": 0}, {"flags": 2}, {"flags": 4}, {"channels": 5},
                                    {"despill": 2}, {"size": 3}])
def test_bad_v1_headers_rejected(kwargs):
    with pytest.raises(ValueError):
        parse_request(packet_v1(**kwargs))


def test_unknown_magic_and_wrong_length():
    with pytest.raises(ValueError):
        parse_request(b"CK2REQ09" + packet()[8:])
    with pytest.raises(ValueError):
        parse_request(b"CK2REQ03" + packet()[8:])  # v3 magic needs the 52-byte header
    with pytest.raises(ValueError):
        parse_request(packet()[:32])


def test_size_limits():
    assert MAX_PIXELS == 8192 * 8192 and MAX_PIXELS * 16 < 2 ** 32
    assert parse_request(packet(w=8192, h=8192)).payload_bytes == 2 ** 30
    assert parse_request(packet(w=3456, h=6144)).payload_bytes == 3456 * 6144 * 16
    assert parse_request(packet(w=8192, h=1)).width == 8192
    with pytest.raises(ValueError, match="8192"):
        parse_request(packet(w=8192, h=8193))


def test_read_request_header_by_version():
    for data in (packet(), packet_v1()):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(data + b"pixels")
            assert read_request_header(b) == data
            assert receive(b, 6) == b"pixels"
    a, b = socket.socketpair()
    with a, b:
        a.sendall(b"CK2REQ09" + bytes(40))
        with pytest.raises(ValueError):
            read_request_header(b)


def test_truncated_packet():
    a, b = socket.socketpair()
    with a, b:
        a.sendall(b"short")
        a.shutdown(socket.SHUT_WR)
        with pytest.raises(ConnectionError):
            receive(b, 32)


def test_private_directory(tmp_path):
    p = tmp_path / "engine"
    private_directory(p)
    assert p.stat().st_mode & 0o777 == 0o700
    p.chmod(0o755)
    with pytest.raises(PermissionError):
        private_directory(p)
    link = tmp_path / "link"
    link.symlink_to(p, target_is_directory=True)
    with pytest.raises(PermissionError):
        private_directory(link)


def test_gui_sequence_order_matches_runtime(tmp_path):
    from gui.clips import frame_files
    from corridorkey.video_io import frame_paths
    for n in ("f_1.PNG", "f_10.png", "f_2.png", "notes.txt"):
        (tmp_path / n).touch()
    assert [str(p) for p in frame_files(tmp_path)] == frame_paths(tmp_path)
    assert [p.name for p in frame_files(tmp_path)] == ["f_1.PNG", "f_2.png", "f_10.png"]


def packet_v3(w=16, h=8, frames=3, centre=1, size=None, **kw):
    fields = {"channels": 4, "flags": 0, "despill": 0.5, "scale": 1.0, "color": 0, "method": 0, **kw}
    return REQUEST_V3.pack(REQUEST_MAGIC_V3, w, h, fields["channels"], fields["flags"],
                           fields["despill"], w * h * 16 if size is None else size,
                           fields["scale"], fields["color"], fields["method"], frames, centre)


def test_v3_header_valid():
    assert REQUEST_V3.size == 52 and REQUEST_MAGIC_V3 == b"CK2REQ03"
    got = parse_request(packet_v3(flags=LINEAR, color=2, method=1, scale=0.5))
    assert (got.width, got.height, got.frames, got.centre) == (16, 8, 3, 1)
    assert got.payload_bytes == 2048 and got.temporal  # payload is ONE frame
    assert got.linear and got.color == "blue" and got.method == "max" and got.model_scale == 0.5
    assert not parse_request(packet_v3(frames=1, centre=0)).temporal
    assert parse_request(packet_v3(frames=MAX_FRAMES, centre=8)).frames == 9
    # v1/v2 headers are unchanged and report a single frame.
    assert parse_request(packet()).frames == 1 and parse_request(packet_v1()).centre == 0


@pytest.mark.parametrize("kwargs", [
    {"frames": 0, "centre": 0}, {"frames": 10, "centre": 0}, {"frames": 3, "centre": 3},
    {"frames": 3, "centre": 2 ** 32 - 1}, {"w": 0}, {"channels": 3}, {"flags": 4},
    {"despill": 2.0}, {"scale": 0.1}, {"color": 3}, {"size": 1}, {"w": 8193, "h": 1}])
def test_bad_v3_headers_rejected(kwargs):
    with pytest.raises(ValueError):
        parse_request(packet_v3(**kwargs))


def test_v3_total_pixel_cap():
    assert MAX_TOTAL_PIXELS == 9 * 4096 * 4096
    assert parse_request(packet_v3(w=4096, h=4096, frames=9, centre=4)).frames == 9
    assert parse_request(packet_v3(w=8192, h=8192, frames=2, centre=0)).frames == 2
    with pytest.raises(ValueError, match="total pixels"):
        parse_request(packet_v3(w=4096, h=4097, frames=9, centre=4))
    with pytest.raises(ValueError, match="total pixels"):
        parse_request(packet_v3(w=8192, h=8192, frames=3, centre=1))


def test_read_request_header_v3():
    a, b = socket.socketpair()
    with a, b:
        data = packet_v3()
        a.sendall(data + b"pixels")
        assert read_request_header(b) == data
        assert receive(b, 6) == b"pixels"
