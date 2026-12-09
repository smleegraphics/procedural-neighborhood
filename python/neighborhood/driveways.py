"""Driveway surface shapes (Dec 7, Sam: "ours are much too straight"): the paved body, a pad in
front of the garage, and the radius returns where the drive meets the street.

Sources (docs/RESEARCH.md, Dec 7): Lower Merion caps a single-family drive's paved width at 10 ft
(3.05 m) from the cartway to the building setback (params.drive_width); Haverford, the nearest
township code that spells it out, adds 5 ft (1.5 m) radius returns at the curb on top of the
paving width, within a 32 ft combined limit (Lower Merion's returns unconfirmed). Pad: a two-car
apron in front of the garage door (about 18 ft wide, one car length deep).
"""
from __future__ import annotations

from typing import Callable

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .fit import Frame

PAD_WIDTH = 5.5        # metres across: two cars side by side in front of the garage
PAD_DEPTH = 6.0        # metres out from the garage door: one car length
PAD_MIN = 2.0          # a pad shallower than this isn't one: the body alone
LEAD_IN = 1.0          # metres of plain body kept between the lot line and the pad
PAD_TAPER = (3.0, 4.0)     # metres over which the body widens to the pad (seeded per lot)
PAD_CORNER = (0.6, 1.2)    # corner radius, metres (seeded per lot)
CORNER_SEGMENTS = 4        # segments per quarter circle on the pad's rounded corners (~2 cm at 1.2 m)
RETURN_RADIUS = 1.5    # curb radius returns (Haverford: 5 ft), on top of the body's width
RETURN_SEGMENTS = 6    # segments per quarter circle on the returns' arcs and cuts (~1 cm at 1.5 m)


def with_pad(f: Frame, a_d: float, width: float, b_start: float, b_end: float, outward: float,
             ok: Callable[[Polygon], bool], rng=None) -> Polygon:
    """The drive's in-lot surface: its body (frame a = a_d ± width/2, b_start → b_end, the garage
    door at b_end) widening to a pad in front of the garage on the `outward` side only (sign of
    frame a away from the house: the front door is on the other side, and a pad spilling towards
    it would swallow the front walk), if `ok` accepts what it adds to the body (on the lot, clear
    of the house and neighbours); the body alone if not. The body is placement's, as before.

    Shaped like a poured drive (Dec 7, Sam: the stepped pad read boxy): it tapers out to the pad
    over PAD_TAPER metres, and every corner is rounded to a radius in PAD_CORNER, concave ones by
    a closing and convex ones by an opening, except the garage-door edge (straight and full width
    for the door) and the lot-line end (the street returns take over there). `rng` seeds the taper
    and radius (their midpoints without one)."""
    body = f.rect(a_d - width / 2, a_d + width / 2, b_start, b_end)
    b_pad = max(b_start + LEAD_IN, b_end - PAD_DEPTH)
    if b_end - b_pad < PAD_MIN or PAD_WIDTH <= width:
        return body
    taper = rng.uniform(*PAD_TAPER) if rng else sum(PAD_TAPER) / 2
    r = rng.uniform(*PAD_CORNER) if rng else sum(PAD_CORNER) / 2
    b_t = max(b_start + LEAD_IN, b_pad - taper)            # where the widening starts
    s = 1.0 if outward > 0 else -1.0
    a_in, a_body, a_pad = a_d - s * width / 2, a_d + s * width / 2, a_d - s * width / 2 + s * PAD_WIDTH
    outline = Polygon([f.pt(a_in, b_start), f.pt(a_body, b_start), f.pt(a_body, b_t), f.pt(a_pad, b_pad),
                       f.pt(a_pad, b_end), f.pt(a_in, b_end)])
    if not outline.is_valid:
        outline = outline.buffer(0)
    q = dict(quad_segs=CORNER_SEGMENTS)
    rounded = outline.buffer(r, **q).buffer(-r, **q).buffer(-r, **q).buffer(r, **q)
    lo, hi = sorted((a_in, a_pad))
    keep = unary_union([f.rect(lo, hi, b_end - r, b_end), body.intersection(f.rect(lo, hi, b_start, b_start + r))])
    shape = unary_union([rounded, keep.intersection(outline), body.intersection(f.rect(lo, hi, b_start, b_t))])
    if not isinstance(shape, Polygon):
        return body
    # What the pad adds, less round-off slivers along the body (the buffers move its edges by
    # ~1e-9 m, and a sliver along the house wall would fail `ok` as an overlap).
    added = shape.difference(body.buffer(1e-6, join_style="mitre"))
    return shape if added.is_empty or ok(added) else body


def returns(drive, pavement, allowed, mouth, reach: float, crossing=None, width: float = 0.0):
    """The radius returns where `drive` meets the street: the concave corners between the drive's
    sides and the road edge filled to RETURN_RADIUS (a morphological closing of drive ∪ road),
    near the `mouth` only (within `reach` of it), on land the drive may pave (`allowed`). With
    `crossing` (where the centreline meets the road edge), held within width/2 + RETURN_RADIUS of
    it: a drive meeting a curved road at a slant would otherwise fill a long sliver on its
    acute side (an 11 m opening; Haverford caps paving + radii at 32 ft)."""
    window = Point(mouth).buffer(reach + 2 * RETURN_RADIUS, quad_segs=RETURN_SEGMENTS)
    road = pavement.intersection(window)
    near = drive.intersection(window)
    if near.is_empty or road.is_empty:
        return Polygon()
    both = near.union(road)
    # RETURN_SEGMENTS, not shapely's default 16: the extra vertices cost grass creep, which unions
    # every paving outline (~2 s a plan).
    closed = both.buffer(RETURN_RADIUS, quad_segs=RETURN_SEGMENTS, join_style="round") \
        .buffer(-RETURN_RADIUS, quad_segs=RETURN_SEGMENTS, join_style="round")
    fill = closed.difference(both).intersection(allowed).intersection(near.buffer(RETURN_RADIUS, quad_segs=RETURN_SEGMENTS))
    fill = fill.intersection(road.buffer(RETURN_RADIUS + 0.05, quad_segs=RETURN_SEGMENTS))
    if crossing is not None:
        fill = fill.intersection(Point(crossing).buffer(width / 2 + RETURN_RADIUS, quad_segs=RETURN_SEGMENTS))
    # Only the corners against this drive: the closing also fills nooks of the road edge nearby.
    parts = [g for g in getattr(fill, "geoms", [fill]) if isinstance(g, Polygon) and g.distance(near) < 1e-6]
    return unary_union(parts) if parts else Polygon()
