"""Export-time plan checks (neighborhood.plan_checks): one call runs every stage's checks."""
import dataclasses

from neighborhood.params import LayoutParams
from neighborhood.plan import make_plan
from neighborhood.plan_checks import check_plan, plan_checks


def test_a_generated_plan_passes_and_faults_name_their_stage():
    plan = make_plan(LayoutParams(seed=7))
    assert check_plan(plan) == []
    stages = [stage for stage, _ in plan_checks(plan)]
    assert len(stages) == len(set(stages)) and stages[0] == "Streets" and stages[-1] == "Surroundings"
    broken = dataclasses.replace(plan, cameras=[c for c in plan.cameras if c.lot != plan.houses[0].lot])
    problems = check_plan(broken)
    assert problems and all(p.startswith("Cameras: ") for p in problems), problems
