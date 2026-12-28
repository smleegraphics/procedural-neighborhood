"""The crack detail tile (road_cracks): deterministic, seamless, never straight."""
import numpy as np
import pytest

from neighborhood import road_cracks as rc


@pytest.fixture(scope="module")
def tile():
    return rc.bake(7)


def test_bake_is_deterministic_per_seed(tile):
    again = rc.bake(7)
    assert all(np.array_equal(a, b) for a, b in zip(tile, again))
    assert not np.array_equal(tile[0], rc.bake(8)[0])


def test_tile_is_seamless(tile):
    """Opposite edges meet as neighbours do inside: the step from the last column (row) to the
    first is no bigger than the steps between interior neighbours, and a crack leaving one edge
    carries on from the other."""
    for img in tile:
        a = img.astype(np.int16)
        for b in (a, a.T):
            inner = np.abs(np.diff(b, axis=1)).mean(axis=0)
            edge = np.abs(b[:, -1] - b[:, 0]).mean()
            assert edge <= np.percentile(inner, 99), (edge, np.percentile(inner, 99))
    v = tile[0].astype(np.int16)
    dark = (v < 140)
    for last, first in ((dark[:, -1], dark[:, 0]), (dark[-1], dark[0])):
        rows = np.flatnonzero(last)
        assert len(rows) > 0                                    # some crack does cross the edge
        near = np.array([first[max(r - 3, 0):r + 4].any() for r in rows])
        assert near.mean() > 0.9


def test_no_long_straight_runs():
    """Every 30 cm of every crack strays more than 3 mm (1.5 px) from its own chord."""
    span, tol = 0.30, 0.003
    n = int(span / rc.STEP)
    for c in rc.crack_paths(7):
        p = np.asarray(c.pts)
        if len(p) <= n:
            continue
        a, d = p[:-n], p[n:] - p[:-n]
        ln = np.linalg.norm(d, axis=1)
        dev = np.zeros(len(a))
        for k in range(1, n):
            q = p[k:k + len(a)] - a
            dev = np.maximum(dev, np.abs(q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0]) / ln)
        assert dev.min() > tol, (c.kind, dev.min())


def test_cracks_branch_taper_and_some_are_sealed():
    cs = rc.crack_paths(7)
    kinds = {k: sum(c.kind == k for c in cs) for k in ("major", "trunk", "transverse", "alligator", "craze", "branch")}
    assert all(kinds.values()) and kinds["branch"] > kinds["trunk"]
    assert 0.02 <= max(max(c.widths) for c in cs) <= 0.05            # widest 2-5 cm
    assert all(c.widths[-1] <= rc.HAIRLINE + 1e-9 for c in cs)       # tips run out to hairlines
    assert any(c.sealed for c in cs) and not all(c.sealed for c in cs)


def test_write_tile_reuses_its_files(tmp_path):
    a = rc.write_tile(7, tmp_path)
    assert all(p.exists() for p in a)
    mt = [p.stat().st_mtime_ns for p in a]
    assert rc.write_tile(7, tmp_path) == a and [p.stat().st_mtime_ns for p in a] == mt
    assert rc.write_tile(8, tmp_path) != a


def test_size_classes_few_big_many_small():
    """A few long, wide majors; many fine hairline networks; the majors several times wider."""
    cs = rc.crack_paths(7)
    length = lambda c: (len(c.pts) - 1) * rc.STEP
    widest = lambda kind: max(max(c.widths) for c in cs if c.kind == kind)
    majors, craze = [c for c in cs if c.kind == "major"], [c for c in cs if c.kind == "craze"]
    assert len(majors) <= 3 and max(length(c) for c in majors) >= 4.0      # rare and long (a fork no longer ends them)
    assert len(craze) >= 5 * len(majors)                                     # hairlines common
    assert widest("major") >= 0.03 and widest("craze") <= 0.007
    assert widest("major") > 3 * widest("craze")


def _repeat(samples, angle_deg, tile):
    """Peak autocorrelation (lags 1-20 m) of the crack multiplier along a 40 m x 3 m road strip
    running at `angle_deg`, every read fully on (the worst case: the material's noise masks only
    break it up more)."""
    a = np.radians(angle_deg)
    d, nrm = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    res = 0.02
    t, w = np.arange(0, 40.0, res), np.arange(-1.5, 1.5, 0.05)
    xy = (t[:, None, None] * d + w[None, :, None] * nrm + np.array([123.4, -56.7])).reshape(-1, 2)
    f = rc.composite(tile, xy, samples).reshape(len(t), len(w))
    f = f - f.mean()
    spec = np.fft.rfft(f, n=2 * len(t), axis=0)
    ac = np.fft.irfft(spec * np.conj(spec), axis=0)[:len(t)].sum(axis=1)
    ac = ac / ac[0] * len(t) / (len(t) - np.arange(len(t)))      # unbiased: per overlapping sample
    lags = np.arange(len(t)) * res
    return ac[(lags >= 1.0) & (lags <= 20.0)].max()


def test_reads_hide_the_tile_period(tile):
    """One straight read repeats exactly every 8 m along an axis-aligned road; the material's reads
    (non-multiple sizes, each turned) leave no strong repeat along a road in any direction."""
    one = (rc.Sample(1.0, 0.0, (0.0, 0.0), 0.0, 0.0),)
    assert _repeat(one, 0, tile[0]) > 0.95
    worst = max(_repeat(rc.SAMPLES, a, tile[0]) for a in range(0, 180, 15))
    assert worst < 0.25, worst
    sizes = sorted(s.size for s in rc.SAMPLES)
    assert all(abs(b / a - round(b / a)) > 0.1 for i, a in enumerate(sizes) for b in sizes[i + 1:])
