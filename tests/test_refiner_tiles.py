"""The CK2 refiner in stripes (low-VRAM mode) against the whole frame (CPU, fp32, a small random refiner)."""
import torch

from corridorkey_respill.refiner import CNNRefiner, FullResRefiner, _Tiler, refine_fullres


def _random_refiner(extra=(16, 1)):
    torch.manual_seed(0)
    ref = FullResRefiner(hidden=16, despill=True, extra_dilations=extra)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.2)
    return ref.eval()


def test_stripes_match_whole_frame():
    net = _random_refiner().net
    x = torch.rand(1, 13, 70, 53)
    with torch.no_grad():
        whole = net(x)
        for rows in (8, 17, 70, 200):          # stripes smaller than the borders, uneven, one, larger than the frame
            got = _Tiler(net, rows, {}).run(x)
            assert got.shape == whole.shape
            assert torch.allclose(got, whole, atol=2e-4, rtol=1e-4), (rows, float((got - whole).abs().max()))


def test_refine_fullres_stripes():
    ref = _random_refiner(extra=())
    torch.manual_seed(1)
    rgb, alpha = torch.rand(2, 3, 40, 48) * 0.6, torch.rand(2, 1, 40, 48)
    fg, n, g = (torch.rand(2, 3, 40, 48) * 0.6 for _ in range(3))
    with torch.no_grad():
        ref.tile = None
        whole = refine_fullres(ref, rgb, alpha, fg, n, g)
        ref.tile = 48 * 9                      # 9-row stripes
        stripes = refine_fullres(ref, rgb, alpha, fg, n, g)
    for a, b in zip(whole, stripes):
        assert torch.allclose(a, b, atol=1e-4), float((a - b).abs().max())


def test_plain_cnn_refiner_untouched():
    assert not hasattr(CNNRefiner, "tile")
