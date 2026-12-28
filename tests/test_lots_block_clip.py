"""Lots stay inside their own block (lots._clip_to_block).

On the map every block edge is a road, so clipping must change nothing: map lots are locked to the
pickle hash taken on main 32f204d (scripts/analysis/hash_streets.py lots ...), every road network × seeds 0-49.
The ring past the map has block edges with no road; its lots must not cross them.
"""
import hashlib
import json
import pickle
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from neighborhood.lots import GRID, plan_lots
from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import plan_ring_streets, plan_streets

LOCK = json.loads((Path(__file__).parent / "data" / "lots_pickle_sha256.json").read_text())


@pytest.mark.parametrize("network", ROAD_NETWORKS)
def test_map_lots_match_the_lock(network):
    changed = []
    for s in range(50):
        params = LayoutParams(seed=s, road_network=network)
        lots = plan_lots(plan_streets(params), params)
        if hashlib.sha256(pickle.dumps(lots, protocol=4)).hexdigest() != LOCK[f"{network}-{s}"]:
            changed.append(s)
    assert changed == [], f"plan_lots changed for {network} seeds {changed}"


@pytest.mark.parametrize("seed", (7, 1, 42))
def test_ring_lots_stay_in_their_block(seed):
    params = LayoutParams(seed=seed)
    ring = plan_ring_streets(plan_streets(params), params, 400.0)
    lots = plan_lots(ring, params)
    assert all(l.block is not None for l in lots)
    for l in lots:
        lot = Polygon(l.polygon)
        # inside to overlay precision: lots are snapped to a GRID, so an edge along a block line may sit
        # up to GRID past it (before the fix: 2,400-4,700 m² per plan outside)
        assert lot.difference(Polygon(ring.blocks[l.block].polygon)).area <= GRID * lot.length, l.id
