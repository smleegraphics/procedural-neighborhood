"""lots._open: overlay residue narrower than SLIVER is removed, real ground is kept as it is."""
from shapely.geometry import MultiPolygon, Polygon, box

from neighborhood.lots import GRID, SLIVER, _open


def test_a_millimetre_wide_strip_vanishes():
    """A gridded 1 mm x 5 m edge strip has area 5e-3 m², far over GRID², so only a width test drops it."""
    assert _open(box(0, 0, 5, 0.001)).is_empty


def test_a_centimetre_strip_and_a_rectangle_are_kept_unchanged():
    for g in (box(0, 0, 5, 0.01), box(0, 0, 4, 3)):
        out = _open(g)
        assert out.symmetric_difference(g).area < GRID * GRID, out


def test_a_sliver_hanging_off_a_rectangle_is_cut_and_the_rectangle_kept():
    g = box(0, 0, 4, 3).union(box(4, 1.5, 9, 1.5 + SLIVER / 5))
    out = _open(g)
    assert out.symmetric_difference(box(0, 0, 4, 3)).area < GRID * GRID, out.bounds


def test_parts_joined_by_a_sub_sliver_neck_come_apart():
    neck = Polygon([(4, 1.5), (6, 1.5), (6, 1.5 + SLIVER / 5), (4, 1.5 + SLIVER / 5)])
    out = _open(box(0, 0, 4, 3).union(neck).union(box(6, 0, 10, 3)))
    assert isinstance(out, MultiPolygon) and len(out.geoms) == 2


def test_empty_in_empty_out():
    assert _open(Polygon()).is_empty
