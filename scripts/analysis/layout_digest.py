"""Hash the plans (streets, lots, house placement, houses, yards) for a range of seeds. Run in .venv and in hython: the digests must match.

    .venv/bin/python scripts/analysis/layout_digest.py
    hython scripts/analysis/layout_digest.py
"""
import dataclasses
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

from neighborhood.params import ROAD_NETWORKS, LayoutParams  # noqa: E402
from neighborhood.plan import make_plan  # noqa: E402

h = hashlib.sha256()
for road_network in ROAD_NETWORKS:
    for seed in range(1, 21):
        plan = make_plan(LayoutParams(seed=seed, road_network=road_network))
        data = dataclasses.asdict(plan)
        h.update(json.dumps(data, sort_keys=True).encode())   # json writes floats exactly (repr)
print(f"python {sys.version.split()[0]}  layouts 60  digest {h.hexdigest()[:16]}")
