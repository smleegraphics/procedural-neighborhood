"""Roof slabs, gable prisms and boxes: closed, outward-facing, the right height, covering their part."""
import math

import pytest
import shapely
from shapely.geometry import Polygon

from neighborhood import house_geometry as hg
from neighborhood.usd_checks import _solid_problems


def _rect(w, d, angle_deg, at=(37.0, -12.0)):
    """A w × d rectangle turned by angle_deg, counter-clockwise."""
    a = math.radians(angle_deg)
    u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    pts = [(0, 0), (w, 0), (w, d), (0, d)]
    return [(at[0] + u[0] * x + v[0] * y, at[1] + u[1] * x + v[1] * y) for x, y in pts], u, v


CASES = [(kind, along, angle) for kind in ("gable", "hip", "shed") for along in ("long", "short")
         for angle in (0.0, 23.0, 151.0)]


@pytest.mark.parametrize("kind,along,angle", CASES)
def test_roof_slab_is_closed_covers_its_part_and_has_the_right_ridge(kind, along, angle):
    fp, u, v = _rect(10.0, 6.0, angle)
    axis = u if along == "long" else v          # hip ignores it and takes the long side
    eave, pitch, o, t = 5.0, 35.0, 0.4, 0.2
    top = hg.roof_faces(fp, kind, axis, pitch, eave, o, t)
    shell = hg.slab(top, t)
    assert not _solid_problems(shell)
    cover = shapely.union_all([Polygon([p[:2] for p in f]).buffer(0) for f in top])
    assert Polygon(fp).difference(cover).area < 1e-6
    high = max(p[2] for f in top for p in f)
    if kind == "shed":
        a0, a1, _, _ = hg.extents(fp, *hg.frame(axis))
        assert math.isclose(high, eave + t + (a1 - a0) * math.tan(math.radians(pitch)))
    else:
        span = 6.0 if (kind == "hip" or along == "long") else 10.0
        assert math.isclose(high, eave + t + hg.ridge_height(span, pitch))


def test_gable_prism_fills_the_gable_end_up_to_the_slab():
    fp, u, _ = _rect(10.0, 6.0, 23.0)
    prism = hg.gable_prism(fp, u, 35.0, 5.0, 0.2)
    assert not _solid_problems(prism)
    assert math.isclose(max(p[2] for f in prism for p in f), 5.0 + hg.ridge_height(6.0, 35.0))


def test_box_is_closed_whichever_way_its_outline_runs():
    fp, _, _ = _rect(3.0, 2.0, 70.0)
    assert not _solid_problems(hg.box(fp, 0.45, 2.9))
    assert not _solid_problems(hg.box(list(reversed(fp)), 0.45, 2.9))
