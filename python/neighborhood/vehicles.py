"""Car classes with real dimensions (docs/PLAN.md §4.5): what a stand-in or a real model is sized to.

Each class is sized to one current US model, base trim (2025 spec listings, checked Dec 5;
inches and pounds converted, rounded to the centimetre and 5 kg): length, width without mirrors
and height overall, wheelbase, kerb mass. Sources: Edmunds / KBB / Auto123 spec pages for
the Camry LE, Civic Sport hatchback, RAV4 LE, Highlander LE FWD and Sienna LE. The pickup's
wheelbase is Ford's 2024 tech-spec sheet (SuperCrew 5.5 ft box); its length, width, height and
mass are typical published figures NOT yet confirmed for that configuration. Track, tyre
rolling radius and tyre width are estimates for the class (not from a spec sheet).
Every class keeps its wheels inside its body length, nose along +X, base on z = 0.
"""
from __future__ import annotations

import math

from dataclasses import dataclass


@dataclass(frozen=True)
class CarClass:
    name: str
    length: float          # m
    width: float           # m, body without mirrors
    height: float          # m
    wheelbase: float       # m
    track: float           # m, wheel centre to wheel centre across
    wheel_radius: float    # m, loaded rolling radius
    wheel_width: float     # m
    mass: float            # kg, kerb mass
    example: str


CAR_CLASSES: dict[str, CarClass] = {c.name: c for c in (
    CarClass("sedan", 4.92, 1.84, 1.45, 2.82, 1.60, 0.33, 0.22, 1565.0, "mid-size sedan (Camry LE: 193.5 x 72.4 x 56.9 in, wb 111.2 in, 3,450 lb)"),
    CarClass("hatchback", 4.55, 1.80, 1.42, 2.74, 1.56, 0.32, 0.21, 1350.0, "compact hatchback (Civic Sport hatch: 179 x 70.9 x 55.7 in, wb 107.7 in, 2,976 lb)"),
    CarClass("suv", 4.60, 1.85, 1.70, 2.69, 1.60, 0.36, 0.23, 1585.0, "compact SUV (RAV4 LE: 180.9 x 73.0 x 67.0 in, wb 105.9 in, 3,490 lb)"),
    CarClass("suv_large", 4.95, 1.93, 1.73, 2.85, 1.66, 0.37, 0.24, 1885.0, "mid-size 3-row SUV (Highlander LE FWD: 194.9 x 76.0 x 68.1 in, wb 112 in, 4,155 lb)"),
    CarClass("minivan", 5.17, 1.99, 1.74, 3.06, 1.70, 0.36, 0.23, 2090.0, "minivan (Sienna LE: 203.7 x 78.5 x 68.5 in, wb 120.5 in, 4,610 lb)"),
    CarClass("pickup", 5.89, 2.03, 1.96, 3.69, 1.71, 0.40, 0.27, 2250.0, "full-size crew-cab pickup (F-150 SuperCrew 5.5 ft: wb 145.4 in; rest unconfirmed)"),
)}
CLASS_NAMES = tuple(CAR_CLASSES)
MAX_STEER = 35.0           # degrees: the inner front wheel at full lock (passenger cars ~35-40 deg; the low end)


def min_turn_radius(c: CarClass) -> float:
    """Tightest radius the middle of the rear axle can follow (bicycle model): the inner front
    wheel at MAX_STEER. A mid-size sedan gives a 12.6 m kerb-to-kerb circle (a Camry's is 11.6 m)."""
    return c.wheelbase / math.tan(math.radians(MAX_STEER)) + c.track / 2


def class_weights(params) -> dict[str, float]:
    """Class -> weight from the car mix settings (LayoutParams.car_mix_*)."""
    return {n: float(getattr(params, f"car_mix_{n}")) for n in CLASS_NAMES}


def pick_class(r, weights: dict[str, float], fits=lambda c: True) -> CarClass | None:
    """A weighted pick among the classes that fit; None if none fits or all weights are zero."""
    cands = [(CAR_CLASSES[n], w) for n, w in weights.items() if w > 0 and fits(CAR_CLASSES[n])]
    total = sum(w for _, w in cands)
    if total <= 0:
        return None
    u, acc = r.random() * total, 0.0
    for c, w in cands:
        acc += w
        if u < acc:
            return c
    return cands[-1][0]
