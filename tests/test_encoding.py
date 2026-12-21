"""The colour conversions against the trainer's formulas (CPU, no weights)."""
import numpy as np
import torch

from corridorkey_respill import encoding as enc
from corridorkey_respill.hints import KeyHint, MatteEdit, detect_screen, hsv_key


def test_asinh_roundtrip_and_bound():
    lin = torch.tensor([-0.1, 0.0, 1e-4, 0.18, 1.0, 5.0, 100.0])
    assert torch.allclose(enc.ck2_colour_to_linear(enc.linear_to_asinh(lin)), lin, rtol=1e-5, atol=1e-7)
    assert torch.isfinite(enc.ck2_colour_to_linear(torch.tensor([50.0]))).all()   # bounded like training


def test_gf_input_matches_trainer_formula():
    lin = torch.rand(1, 3, 8, 8) * 1.5
    x22 = lin.clamp(min=0).pow(1 / 2.2).clamp(0, 1)                         # trainer: dataset 2.2 encoding
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    assert torch.allclose(enc.linear_to_gf_rgb(lin), (x22 - mean) / std, atol=1e-6)
    assert torch.allclose(enc.gf_colour_to_linear(x22), lin.clamp(0, 1), atol=1e-5)


def test_gf_rgb_from_ck2_input_is_exact_inverse():
    lin = torch.rand(1, 3, 8, 8)
    a = enc.asinh_rgb_to_gf_rgb(enc.linear_to_asinh(lin))
    assert torch.allclose(a, enc.linear_to_gf_rgb(lin), atol=1e-5)


def test_resize_linear_identity_and_mean():
    x = torch.rand(1, 3, 16, 16)
    assert enc.resize_linear(x, (16, 16)) is x
    y = enc.resize_linear(torch.full((1, 1, 32, 32), 0.3), (8, 20))
    assert y.shape == (1, 1, 8, 20) and torch.allclose(y, torch.full_like(y, 0.3), atol=1e-6)


def _plate(screen_rgb, h=64, w=96):
    img = np.empty((h, w, 3), np.float32)
    img[:] = screen_rgb
    img[16:48, 32:64] = (0.8, 0.7, 0.6)                                       # a skin-ish subject
    return img


def test_key_and_detection():
    green, blue = _plate((0.2, 0.75, 0.25)), _plate((0.15, 0.3, 0.8))
    assert detect_screen(green)[0] == "green" and detect_screen(blue)[0] == "blue"
    k = hsv_key(green, 35, 85, 40, 40, 5)
    assert k[32, 48] == 1.0 and k[2, 2] == 0.0
    # a green key on a blue screen marks the whole frame as subject (why --screen exists)
    assert hsv_key(blue, 35, 85, 40, 40, 5).mean() == 1.0
    kh = KeyHint("auto")
    lin = torch.from_numpy(blue.transpose(2, 0, 1))[None].pow(2.2)
    out = kh.from_linear(lin)
    assert kh.chosen == "blue" and out[0, 0, 2, 2] == 0 and out[0, 0, 32, 48] == 1


def test_matte_edit():
    m = np.zeros((40, 40), np.float32)
    m[15:25, 15:25] = 1.0
    assert MatteEdit(grow=3)(m).sum() > m.sum() > MatteEdit(grow=-3)(m).sum()
    assert MatteEdit(invert=True)(m)[0, 0] == 1.0
    b = MatteEdit(blur=2)(m)
    assert 0 < b[14, 20] < 1


def _frame(screen_rgb, screen_share):
    """A 2.2-gamma frame whose left `screen_share` of the width is the screen, the rest a skin-ish subject."""
    img = np.empty((60, 100, 3), np.float32)
    img[:] = (0.8, 0.7, 0.6)
    img[:, :int(round(screen_share * 100))] = screen_rgb
    return img


GREEN, BLUE, BLACK = (0.2, 0.75, 0.25), (0.15, 0.3, 0.8), (0.0, 0.0, 0.0)


def test_screen_detection_over_the_clip():
    import pytest
    from corridorkey_respill.hints import detect_screen_clip
    fade = [np.zeros((60, 100, 3), np.float32)] * 2                       # starts black
    close_up = [_frame(GREEN, 0.03)]                                       # subject fills the frame
    assert detect_screen_clip(fade + close_up + [_frame(GREEN, 0.6)] * 4)[0] == "green"
    assert detect_screen_clip(fade + [_frame(BLUE, 0.5)] * 3)[0] == "blue"
    with pytest.raises(ValueError, match="none of the"):
        detect_screen_clip(fade)
    with pytest.raises(ValueError, match="cannot tell"):                   # the clip changes screen colour
        detect_screen_clip([_frame(GREEN, 0.6)] * 4 + [_frame(BLUE, 0.6)] * 2)
    kh = KeyHint("auto")
    kh.prepare(fade + [_frame(BLUE, 0.5)] * 3)
    assert kh.chosen == "blue"
    lin = torch.from_numpy(_frame(BLUE, 0.5).transpose(2, 0, 1))[None].pow(2.2)
    assert float(kh.from_linear(lin)[0, 0, 30, 10]) == 0.0                # the screen side keyed out
