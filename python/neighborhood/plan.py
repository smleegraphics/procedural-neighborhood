"""The whole plan for one set of settings: every stage, run in chain order.

Each stage is deterministic given the settings, so the Houdini stages, the export and
the manifest all ask for the plan from `layout_params` and always agree.

Stage memo. Every stage declares the settings it reads (STAGES) and is run with a view of
the settings that refuses any other field, so the declaration can't drift from the code. A
stage's result is shared between plans whose settings agree on its key: its own fields and
those of every stage it takes results from. Changing a yard setting re-runs yards and what
uses them; streets and lots come from the cache. Callers must treat plans and stage results
as read-only; tests/test_plan_cache.py checks that a full export leaves them equal to a
fresh build.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from .cameras import Camera, plan_cameras
from .curbs import plan_curbs
from .grade import plan_grade, ramp_sites
from .ground import Piece, plan_ground
from .trees import Tree, plan_trees
from .mobility import Mobility, build_mobility
from .traffic import Agent, Household, plan_traffic
from .environment import Environment, plan_environment
from .houses import House, plan_houses
from .lots import Lot, plan_lots
from .night import HouseLights, Streetlight, plan_house_lights, plan_streetlights
from .params import LayoutParams
from .placement import Placement, plan_placement
from .street_edge import StreetEdge, plan_street_edges
from .streets import StreetNetwork, plan_streets
from .surroundings import Surroundings, plan_surroundings
from .yards import Yard, plan_yards


@dataclass
class Plan:
    params: LayoutParams
    net: StreetNetwork
    edges: list[StreetEdge]       # one per road, in road id order: sidewalk, stone wall
    lots: list[Lot]
    placements: list[Placement]   # one per lot, in lot order
    houses: list[House]           # one per placed footprint, in lot order
    yards: list[Yard]             # one per lot, in lot order
    ground: list[Piece]           # verges and open space: the land no road or lot owns
    trees: list[Tree]             # street, yard and woods trees
    mobility: Mobility            # lane graph, parking slots, walk graph
    households: list[Household]   # one per house: cars and people
    agents: list[Agent]           # parked and driving cars, walkers
    cameras: list[Camera]         # three per house, in lot order
    environment: Environment
    surroundings: Surroundings    # past the map edge: ground to the horizon, ring trees and houses
    streetlights: list[Streetlight]   # posts along the streets (night.py)
    house_lights: list[HouseLights]   # per house: which windows and porch lights are lit, and when


@dataclass(frozen=True)
class Stage:
    run: Callable[..., Any]       # run(*results of `inputs`, settings view)
    inputs: tuple[str, ...]       # earlier stages whose results it takes, in argument order
    reads: frozenset[str]         # the settings it may read


def _stage(run, inputs: tuple[str, ...], reads: str) -> Stage:
    return Stage(run, inputs, frozenset(reads.split()))


# In chain order: every stage's inputs come before it.
STAGES: dict[str, Stage] = {
    "net": _stage(plan_streets, (),
                  "seed road_network map_width map_depth green_blocks_max arterial_width collector_width local_width "
                  "bulb_radius exit_turnaround"),
    "edges": _stage(plan_street_edges, ("net",), "seed sidewalk_share stone_wall_share one_sided_sidewalk_share curbless_share"),
    "lots": _stage(plan_lots, ("net",),
                   "seed home_density verge lot_frontage_min lot_frontage_max lot_depth_min lot_depth_max min_lot_area flag_lot_share "
                   "setback_min setback_max setback_jitter side_yard rear_yard house_width_min house_depth_min drive_width"),
    "placements": _stage(plan_placement, ("net", "lots"),
                         "seed setback_min setback_max setback_jitter side_yard rear_yard house_width_min house_width_max "
                         "house_depth_min house_depth_max drive_width style_weight_stone_colonial style_weight_tudor_revival "
                         "style_weight_clapboard_colonial style_weight_stone_ranch"),
    "ramps": _stage(ramp_sites, ("net", "edges", "placements"), "verge drive_width"),
    "houses": _stage(plan_houses, ("placements",), "seed storey_height house_tone"),
    "yards": _stage(plan_yards, ("net", "lots", "placements", "houses", "edges", "ramps"),
                    "seed verge drive_width patio_share pool_share drive_lamp_share hoop_share shed_share play_set_share max_paved_share "
                    "grass_creep"),
    "ground": _stage(plan_ground, ("net", "lots", "yards", "edges", "ramps"), "verge"),
    "grade": _stage(plan_grade, ("net", "edges", "yards", "ramps"), "verge"),
    "curbs": _stage(plan_curbs, ("net", "edges", "ground", "grade"), ""),
    "trees": _stage(plan_trees, ("net", "yards", "ground", "houses"),
                    "seed verge street_tree_share yard_trees_max woods_spacing parkland_spacing back_woods_depth"),
    "mobility": _stage(build_mobility, ("net", "lots", "placements", "houses", "yards", "trees"), "seed verge drive_width kerb_parking_share"),
    "traffic": _stage(plan_traffic, ("net", "houses", "mobility"),
                      "seed loop_seconds sample_hz cars_home_share moving_cars walkers car_speed_scale walk_speed "
                      "car_paint_neutral_share kerb_parked_share car_mix_sedan car_mix_hatchback car_mix_suv "
                      "car_mix_suv_large car_mix_minivan car_mix_pickup agent_physics people_skinned"),   # last two: read by the agents' USD
    "cameras": _stage(plan_cameras, ("placements", "houses", "yards", "trees"),
                      "camera_height camera_sensor camera_fov storey_height seed"),   # storey, seed: the houses as built (kit, details)
    "environment": _stage(plan_environment, (), "seed month day hour cloud_cover haze_distance night_lights"),   # seed, haze: the dome's clouds
    "streetlights": _stage(plan_streetlights, ("net",), "seed"),
    "house_lights": _stage(plan_house_lights, ("houses",), "seed storey_height"),
    "surroundings": _stage(plan_surroundings, ("net",),
                           "seed map_width map_depth hill_height haze_distance ring_tree_cover surroundings_near"),
}

# Settings no plan stage reads: the USD export reads them directly (neighborhood_houdini.export),
# so changing one re-dresses the scene without re-running any stage.
EXPORT_SETTINGS: frozenset[str] = frozenset({"ground_shading", "ground_normals", "night_pools", "camera_night_mode"})

def _key_fields() -> dict[str, tuple[str, ...]]:
    """Each stage's cache key: its own settings and those of every stage upstream of it."""
    out: dict[str, set[str]] = {}
    for name, st in STAGES.items():
        out[name] = set(st.reads).union(*(out[i] for i in st.inputs))
    return {name: tuple(sorted(f)) for name, f in out.items()}


KEY_FIELDS = _key_fields()

# Results kept per stage. A cook's stages can see a few distinct settings (an HDA overriding
# a setting downstream), and spare entries let undo/redo of a parameter change hit the cache.
STAGE_CACHE_SIZE = 8
_cache: dict[str, OrderedDict] = {name: OrderedDict() for name in STAGES}
# Stage runs per stage since the last clear (tests read it to check what a change re-runs).
runs: Counter = Counter()


class StageSettings:
    """The settings one stage may read. Any other field raises: a stage that reads a setting
    it hasn't declared would otherwise be reused from the cache when that setting changes."""
    __slots__ = ("_params", "_reads", "_stage")

    def __init__(self, params: LayoutParams, reads: frozenset[str], stage: str):
        self._params, self._reads, self._stage = params, reads, stage

    def __getattr__(self, name: str):
        if name not in self._reads:
            raise AttributeError(f"plan stage {self._stage!r} reads setting {name!r}, which isn't in its "
                                 f"declared settings (neighborhood.plan.STAGES)")
        return getattr(self._params, name)


def _ancestors(names) -> set[str]:
    out, todo = set(), list(names)
    while todo:
        n = todo.pop()
        if n not in out:
            out.add(n)
            todo += STAGES[n].inputs
    return out


def _results(params: LayoutParams, names, shared: bool) -> dict[str, Any]:
    """Results of the stages `names` and what they need, from the shared cache if `shared`."""
    need = _ancestors(names)
    done: dict[str, Any] = {}
    for name, st in STAGES.items():
        if name not in need:
            continue
        cache = _cache[name]
        key = tuple(getattr(params, f) for f in KEY_FIELDS[name])
        if shared and key in cache:
            cache.move_to_end(key)
            done[name] = cache[key]
            continue
        done[name] = st.run(*(done[i] for i in st.inputs), StageSettings(params, st.reads, name))
        runs[name] += 1
        if shared:
            cache[key] = done[name]
            if len(cache) > STAGE_CACHE_SIZE:
                cache.popitem(last=False)
    return done


def _plan(params: LayoutParams, shared: bool) -> Plan:
    r = _results(params, STAGES, shared)
    households, agents = r["traffic"]
    return Plan(params, r["net"], r["edges"], r["lots"], r["placements"], r["houses"], r["yards"], r["ground"],
                r["trees"], r["mobility"], households, agents, r["cameras"], r["environment"], r["surroundings"],
                r["streetlights"], r["house_lights"])


def make_plan(params: LayoutParams) -> Plan:
    """The plan for `params`, each stage reused from the cache where its settings are unchanged:
    shared, so don't mutate it."""
    return _plan(params, shared=True)


def plan_stages(params: LayoutParams, names) -> dict[str, Any]:
    """Shared results of the stages `names` (running only what they need), e.g. ("net", "lots")
    for the Lots SOP."""
    return _results(params, names, shared=True)


def stage_result(params: LayoutParams, name: str):
    """One stage's shared result."""
    return plan_stages(params, (name,))[name]


def build_stages(params: LayoutParams, names) -> dict[str, Any]:
    """Fresh, unshared results of the stages `names` and what they need: every one run now."""
    return _results(params, names, shared=False)


def build_plan(params: LayoutParams) -> Plan:
    """A fresh, unshared plan: every stage run now."""
    return _plan(params, shared=False)


def clear_plan_cache() -> None:
    for cache in _cache.values():
        cache.clear()
    runs.clear()
