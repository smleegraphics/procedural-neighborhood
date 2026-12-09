"""Write the sha256 of each plan_streets(...) pickle, and of its plan_lots(...) pickle, for every road
network × seeds 0-49, as JSON (one file per stage).

Run on a commit whose map streets and lots are known good; tests/test_ring_streets.py and
tests/test_lots_block_clip.py check the current code still produces exactly these plans.

    PYTHONPATH=python .venv/bin/python scripts/analysis/hash_streets.py streets tests/data/streets_pickle_sha256.json
    PYTHONPATH=python .venv/bin/python scripts/analysis/hash_streets.py lots tests/data/lots_pickle_sha256.json
"""
import hashlib
import json
import pickle
import sys

from neighborhood.params import ROAD_NETWORKS, LayoutParams
from neighborhood.streets import plan_streets

SEEDS = range(50)


def plan_hash(stage: str, network: str, seed: int) -> str:
    params = LayoutParams(seed=seed, road_network=network)
    out = plan_streets(params)
    if stage == "lots":
        from neighborhood.lots import plan_lots
        out = plan_lots(out, params)
    return hashlib.sha256(pickle.dumps(out, protocol=4)).hexdigest()


if __name__ == "__main__":
    stage, path = sys.argv[1], sys.argv[2]
    out = {f"{n}-{s}": plan_hash(stage, n, s) for n in ROAD_NETWORKS for s in SEEDS}
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(len(out), stage, "plans")
