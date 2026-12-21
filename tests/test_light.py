"""--respill parsing and the formula (CPU, no weights)."""
import numpy as np
import pytest
import torch

from corridorkey_respill.light import (apply_light, hsk_from_light, light_from_hsk, luminance, parse_respill,
                                       parse_respill_list)


def test_named():
    assert parse_respill("auto").auto
    assert parse_respill("black").m == (0.0, 0.0, 0.0)
    assert parse_respill("GRAY").m == (1.0, 1.0, 1.0)
    assert parse_respill("grey").tag == "grey"


def test_hex_takes_hue_and_saturation_strength_one():
    r = parse_respill("#ff8000")
    lin = np.array([1.0, ((0.50196 + 0.055) / 1.055) ** 2.4, 0.0])
    h, s, _ = hsk_from_light(lin)
    assert np.allclose(r.m, light_from_hsk(h, s, 1.0), atol=1e-6)
    assert luminance(r.m) == pytest.approx(1.0, abs=1e-5)
    # brightness of the hex code is ignored: a darker code of the same (linear) hue and saturation is the same
    # light. Single-channel colours keep their hue and saturation when darkened; #804000 would not (the sRGB curve
    # changes the ratio of its channels)
    assert np.allclose(parse_respill("#800000").m, parse_respill("#ff0000").m, atol=1e-6)
    assert parse_respill("ff8000").m == r.m          # '#' optional
    half = parse_respill("#ff8000@0.5")
    assert luminance(half.m) == pytest.approx(0.5, abs=1e-5) and half.tag == "ff8000_s0.5"


def test_black_hex_refused():
    with pytest.raises(ValueError, match="use --respill black"):
        parse_respill("#000000")


def test_rgb_and_hsk():
    assert parse_respill("1,0.25,0.1").m == (1.0, 0.25, 0.1)
    r = parse_respill("hsk:0.6,0.8,1")
    assert np.allclose(r.m, light_from_hsk(0.6, 0.8, 1.0))
    with pytest.raises(ValueError):
        parse_respill("1,-0.5,0")
    with pytest.raises(ValueError):
        parse_respill("purple")


def test_list_duplicates_and_default():
    assert [r.tag for r in parse_respill_list(None)] == [""]
    with pytest.raises(ValueError, match="twice"):
        parse_respill_list(["grey", "gray"])


def test_range_warnings():
    assert parse_respill("black").warnings() == [] and parse_respill("grey").warnings() == []
    w = parse_respill("#0000ff").warnings()              # pure blue at strength 1: channel 13.9
    assert any("channel value" in x for x in w)
    assert any("strength 0.1" in x or "outside" in x for x in parse_respill("#00ff00@0.1").warnings())
    assert parse_respill("#ff8000@0.8").warnings() == []
    assert not any("outside the trained range" in w for w in parse_respill("hsk:0.08,0.9,2").warnings())  # 2 is in
    assert parse_respill("hsk:0.6,0.3,2").warnings() == []


def test_formula_endpoints():
    n, g = torch.rand(2, 3, 4, 5), torch.rand(2, 3, 4, 5)
    assert torch.equal(apply_light(n, g, (0, 0, 0)), n)
    assert torch.allclose(apply_light(n, g, (1, 1, 1)), g)
    m = (2.0, 0.5, 0.0)
    assert torch.allclose(apply_light(n, g, m)[:, 0], n[:, 0] + 2 * (g[:, 0] - n[:, 0]))


@pytest.mark.parametrize("bad", ["nan,0,0", "inf,1,1", "1,-inf,0", "hsk:nan,0.5,1", "hsk:0.5,0.5,inf",
                                 "ff8800@inf", "ff8800@1e999"])
def test_non_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        parse_respill(bad)


def test_screen_auto_in_any_case():
    from corridorkey_respill.hints import KeyHint
    assert KeyHint("AUTO").screen == "auto" and KeyHint(" Auto ").settings is None
