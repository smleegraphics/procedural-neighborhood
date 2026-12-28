"""Every plan check in one call, run on export only.

Interactive cooks (the preview) skip them for speed; `neighborhood_houdini.export.write` (the
HDA's Write USD button and headless `generate`) runs `check_plan` and refuses to write a scene
that fails. The checks themselves live next to what they check.
"""
from __future__ import annotations

from .cameras import check_cameras
from .environment import check_environment
from .ground import check_ground
from .house_facades import check_facades
from .houses import check_houses
from .lots import check_lots
from .mobility import check_mobility
from .placement import check_placement
from .plan import Plan
from .streets import check_network
from .surroundings import check_surroundings
from .traffic import check_traffic, standing
from .trees import check_trees
from .yards import check_yards


def plan_checks(plan: Plan) -> list[tuple[str, callable]]:
    """(stage, check) in chain order; each check returns a list of problems."""
    p = plan.params
    return [
        ("Streets", lambda: check_network(plan.net)),
        ("Lots", lambda: check_lots(plan.net, plan.lots, p)),
        ("House placement", lambda: check_placement(plan.net, plan.lots, plan.placements, p)),
        ("Houses", lambda: check_houses(plan.placements, plan.houses) + check_facades(plan.houses, p.storey_height)),
        ("Yards", lambda: check_yards(plan.net, plan.lots, plan.houses, plan.yards, p, plan.edges)
                          + check_ground(plan.net, plan.lots, plan.yards, plan.ground, p)),
        ("Trees", lambda: check_trees(plan.net, plan.yards, plan.ground, plan.houses, plan.trees)),
        ("Cars & people", lambda: check_mobility(plan.net, plan.lots, plan.placements, plan.houses, plan.mobility, p)
                                  + check_traffic(plan.net, plan.mobility, plan.agents, p, plan.surroundings,
                                                standing(plan.houses, plan.yards, plan.trees))),
        ("Cameras", lambda: check_cameras(plan.houses, plan.cameras, p)),
        ("Environment", lambda: check_environment(plan.environment)),
        ("Surroundings", lambda: check_surroundings(plan.net, plan.surroundings, plan.cameras, p)),
    ]


def check_plan(plan: Plan) -> list[str]:
    """Every stage's problems, each prefixed with its stage."""
    return [f"{stage}: {problem}" for stage, check in plan_checks(plan) for problem in check()]
