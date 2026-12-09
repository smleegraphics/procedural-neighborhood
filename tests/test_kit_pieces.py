"""Kit pieces: every part is a real box inside its piece's width × height × depth, on the wall
side, and the piece fills its KIT size."""
import pytest

from neighborhood.house_facades import KIT
from neighborhood.kit_pieces import PART_COLORS, color, parts


@pytest.mark.parametrize("piece", sorted(KIT))
def test_parts_fill_the_piece_and_stay_inside_it(piece):
    k, bs = KIT[piece], parts(piece)
    assert bs and all(b.part in PART_COLORS and len(color(piece, b.part)) == 3 for b in bs)
    for b in bs:
        for lo, hi in (b.x, b.y, b.z):
            assert hi - lo > 1e-4, (piece, b)
        assert 0 <= b.x[0] and b.x[1] <= k.depth + 1e-9
        assert -k.width / 2 - 1e-9 <= b.y[0] and b.y[1] <= k.width / 2 + 1e-9
        assert -1e-9 <= b.z[0] and b.z[1] <= k.height + 1e-9
    assert abs(min(b.y[0] for b in bs) + k.width / 2) < 1e-9 and abs(max(b.y[1] for b in bs) - k.width / 2) < 1e-9
    assert abs(min(b.z[0] for b in bs)) < 1e-9 and abs(max(b.z[1] for b in bs) - k.height) < 1e-9
