"""Run from the repo root on CPU:  python tests/test_bimamba.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from bimamba import BiMambaEncoder


def test_padding_invariance():
    """A padded sequence must give the same output as the same sequence alone."""
    torch.manual_seed(0)
    enc = BiMambaEncoder(d=32, n_layers=2).eval()
    a, b = torch.randn(40, 1, 32), torch.randn(60, 1, 32)        # (L, B, D)
    batch = torch.zeros(60, 2, 32); batch[:40, 0] = a[:, 0]; batch[:, 1] = b[:, 0]
    pad = torch.zeros(2, 60, dtype=torch.bool); pad[0, 40:] = True
    out = enc(batch, src_key_padding_mask=pad)
    alone = enc(a, src_key_padding_mask=torch.zeros(1, 40, dtype=torch.bool))
    assert torch.allclose(out[:40, 0], alone[:, 0], atol=1e-5), (out[:40, 0] - alone[:, 0]).abs().max()
    assert torch.all(out[40:, 0] == 0), "padded positions should be zeroed"


def test_shape_and_both_directions():
    """Output shape matches input; changing a LATE frame must change an EARLY output
    (proves the backward scan works) and vice versa."""
    torch.manual_seed(0)
    enc = BiMambaEncoder(d=32, n_layers=1).eval()
    x = torch.randn(50, 1, 32); pad = torch.zeros(1, 50, dtype=torch.bool)
    y = enc(x, src_key_padding_mask=pad)
    assert y.shape == x.shape
    x2 = x.clone(); x2[45] += 5.0
    assert not torch.allclose(enc(x2, src_key_padding_mask=pad)[5], y[5]), "early frame blind to future"
    x3 = x.clone(); x3[5] += 5.0
    assert not torch.allclose(enc(x3, src_key_padding_mask=pad)[45], y[45]), "late frame blind to past"


if __name__ == '__main__':
    test_padding_invariance(); test_shape_and_both_directions()
    print('all BiMamba tests passed')