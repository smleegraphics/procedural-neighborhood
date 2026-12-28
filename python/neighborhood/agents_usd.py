"""Cars and people in the USD (docs/PLAN.md §4.5), from the plan's agents.

Layout (WORKSTREAMS rule 12e: anything labelled gets its own instance root and box):

    /World/Traffic/_Prototypes/Car            class: per car class, its real models (car_models,
                                              assets/cars) or, when none is built, a blockout
        /<class>__<model>          reference to the model's /Body (meshes, paint, box collider)
        /<class>__<model>_wheel    reference to its /Wheel (hub at origin, axle along y)
        /<class>__<model>_wheel_R  the same wheel turned 180 deg about z (outer face out on the right)
        /<class>, /<class>_wheel   stand-in: Body + Cabin boxes (colliders on both); a tyre
                                   (cylinder along y) with a hub bar, so the spin reads
    /World/Traffic/Car_000                    driving car: Xform, label "car"; translate + rotateZ
                                              time-sampled at sample_hz
        Body                                  instanceable ref to the car's prototype (a seeded pick per
                                              car among its class's models); paint = constant
                                              primvars:displayColor and float4 primvars:paint here
        Wheel_FL, Wheel_FR                    Xform at the axle; rotateZ = steer (time-sampled)
            Tyre                              instanceable ref to /<class>_wheel; rotateY = spin
        Wheel_RL, Wheel_RR                    the same with no steer op
    Lots/.../ParkedCars/Car_0, Traffic/Kerbside/... parked cars: the same, nothing time-sampled
    /World/Pedestrians/_Prototypes/Person     class: the real people (people_models, assets/people)
        /<avatar>                             reference to the avatar's /Person (mesh, materials,
                                              guide capsule collider); or, when none is built,
                                              the blockout person (parts + capsule) right here
    /World/Pedestrians/Person_000             ref to its avatar (a seeded pick per person); label
                                              "person"; translate + rotateZ time-sampled.
                                              people_skinned: NOT instanceable (Isaac skins only
                                              non-instanced SkelRoots); Anim gets this person's
                                              clip times (people_models.author_walk). Posed:
                                              instanceable

Each pose op also has a default value (the pose at time 0), so anything that reads default
time sees the agent where the manifest says.

Physics, behind `agent_physics` (rule 12c: a kinematic body driven by time-sampled transforms
is not yet checked in Isaac): every car and person root gets RigidBodyAPI (kinematic) and
MassAPI; the colliders sit inside the prototypes (collision on instanceable refs: verified).
Car masses are kerb weights from vehicles.py; a person 70 kg.
"""
from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from . import car_models, people_models
from .usd_author import CAR_PROTOTYPE, PERSON_PROTOTYPE, PROTOTYPE_PARTS, _part
from .usd_looks import set_label
from .vehicles import CAR_CLASSES, CarClass

TIME_CODES_PER_SECOND = 60.0       # the stage's (CLAUDE.md hard rule)
PERSON_MASS = 70.0                 # kg, an adult
PERSON_COLLIDER = (0.25, 1.75)     # capsule radius, height end to end, metres
CABIN_COLOR = (0.10, 0.12, 0.15)
TYRE_COLOR = (0.06, 0.06, 0.06)
HUB_COLOR = (0.55, 0.56, 0.58)
WHEELS = {"FL": (1, 1, True), "FR": (1, -1, True), "RL": (-1, 1, False), "RR": (-1, -1, False)}


def car_parts(c: CarClass) -> dict:
    """Blockout car of class c, facing +X, wheels on z = 0: part -> (size, centre, colour).
    The body runs from half a wheel radius off the ground to 55 % of the roof height; the
    cabin above it, set back a little."""
    clear = 0.5 * c.wheel_radius
    body_top = 0.55 * c.height
    cab_h = c.height - body_top
    return {
        "Body": ((c.length, c.width, body_top - clear), (0.0, 0.0, (clear + body_top) / 2), None),
        "Cabin": ((0.5 * c.length, 0.9 * c.width, cab_h), (-0.05 * c.length, 0.0, body_top + cab_h / 2), CABIN_COLOR),
    }


def wheel_position(c: CarClass, corner: str) -> tuple[float, float, float]:
    sx, sy, _ = WHEELS[corner]
    return (sx * c.wheelbase / 2, sy * c.track / 2, c.wheel_radius)


def _collide(prim: Usd.Prim) -> None:
    UsdPhysics.CollisionAPI.Apply(prim)


def author_car_prototypes(stage: Usd.Stage, classes) -> dict[str, list[tuple[str, str, str]]]:
    """Class prims for each car class used: name -> [(body, left wheel, right wheel)], one per
    model: the class's real models (car_models) when built, else the blockout stand-in."""
    UsdGeom.Xform.Define(stage, CAR_PROTOTYPE.rsplit("/", 2)[0])
    stage.CreateClassPrim(CAR_PROTOTYPE.rsplit("/", 1)[0])
    stage.CreateClassPrim(CAR_PROTOTYPE)
    out = {}
    for name in sorted(classes):
        models = car_models.available().get(name)
        if models:
            out[name] = car_models.author_prototypes(stage, CAR_PROTOTYPE, name, models)
            continue
        c = CAR_CLASSES[name]
        body = f"{CAR_PROTOTYPE}/{name}"
        UsdGeom.Xform.Define(stage, body)
        for part, (size, centre, colour) in car_parts(c).items():
            g = _part(stage, f"{body}/{part}", "box", size, centre)
            if colour is not None:
                g.CreateDisplayColorAttr([colour])
            _collide(g.GetPrim())
        wheel = f"{CAR_PROTOTYPE}/{name}_wheel"
        UsdGeom.Xform.Define(stage, wheel)
        tyre = UsdGeom.Cylinder.Define(stage, f"{wheel}/Tyre")
        tyre.CreateAxisAttr(UsdGeom.Tokens.y)
        tyre.CreateRadiusAttr(c.wheel_radius)
        tyre.CreateHeightAttr(c.wheel_width)
        r, h = c.wheel_radius, c.wheel_width / 2
        tyre.CreateExtentAttr([(-r, -h, -r), (r, h, r)])
        tyre.CreateDisplayColorAttr([TYRE_COLOR])
        _collide(tyre.GetPrim())
        hub = _part(stage, f"{wheel}/Hub", "box", (1.6 * r, c.wheel_width * 1.04, 0.12 * r), (0.0, 0.0, 0.0))
        hub.CreateDisplayColorAttr([HUB_COLOR])
        out[name] = [(body, wheel, wheel)]
    return out


def author_person_prototype(stage: Usd.Stage, skinned: bool = False) -> list[str]:
    """The person prototypes: one per built avatar (people_models), else the blockout."""
    path = PERSON_PROTOTYPE
    UsdGeom.Xform.Define(stage, path.rsplit("/", 2)[0])
    stage.CreateClassPrim(path.rsplit("/", 1)[0])
    stage.CreateClassPrim(path)
    models = people_models.available()
    if models:
        return people_models.author_prototypes(stage, path, models, skinned)
    for name, (shape, size, centre, colour) in PROTOTYPE_PARTS["person"].items():
        g = _part(stage, f"{path}/{name}", shape, size, centre)
        if colour is not None:
            g.CreateDisplayColorAttr([colour])
    r, height = PERSON_COLLIDER
    col = UsdGeom.Capsule.Define(stage, f"{path}/Collider")
    col.CreateAxisAttr(UsdGeom.Tokens.z)
    col.CreateRadiusAttr(r)
    col.CreateHeightAttr(height - 2 * r)
    col.CreateExtentAttr([(-r, -r, -height / 2), (r, r, height / 2)])
    col.AddTranslateOp().Set(Gf.Vec3d(0, 0, height / 2))
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)          # collides, never drawn
    _collide(col.GetPrim())
    return [path]


def _times(n: int, hz: float) -> list[float]:
    return [k / hz * TIME_CODES_PER_SECOND for k in range(n)]


def _sampled(attr: Usd.Attribute, default, values, times) -> None:
    attr.Set(default)
    for t, v in zip(times, values):
        attr.Set(v, Usd.TimeCode(t))


def _heights(grade, x, y):
    """The ground's height under each (x, y) (grade.surface_z), or 0 without a grade."""
    if grade is None:
        return [0.0] * len(x)
    from .grade import surface_z
    return [float(z) for z in surface_z(grade, x, y)]


def _pose(xf: UsdGeom.Xformable, a, times, grade=None) -> None:
    """translate + rotateZ: the default is the pose at time 0; movers add time samples. Each
    pose stands on the ground under it (grade.surface_z: the road, a ramp, an apron, a lot)."""
    tr, rz = xf.AddTranslateOp(), xf.AddRotateZOp()
    if a.motion is None:
        (z0,) = _heights(grade, [a.position[0]], [a.position[1]])
        tr.Set(Gf.Vec3d(a.position[0], a.position[1], z0))
        rz.Set(float(a.heading))
        return
    m = a.motion
    zs = _heights(grade, list(m.x), list(m.y))
    p0 = Gf.Vec3d(m.x[0], m.y[0], zs[0])
    _sampled(tr.GetAttr(), p0, [Gf.Vec3d(x, y, z) for x, y, z in zip(m.x, m.y, zs)], times)
    _sampled(rz.GetAttr(), float(a.heading), [float(h) for h in m.heading], times)


def _physics(prim: Usd.Prim, mass: float) -> None:
    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb.CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))


def _group(stage: Usd.Stage, path: str) -> None:
    parent = path.rsplit("/", 1)[0]
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)


def author_car(stage: Usd.Stage, path: str, a, protos, hz: float, physics: bool, seed: int = 0,
               grade=None) -> UsdGeom.Xform:
    c = CAR_CLASSES[a.car_class]
    body_proto, wheel_left, wheel_right = car_models.pick(protos[a.car_class], seed, a.name)
    _group(stage, path)
    xf = UsdGeom.Xform.Define(stage, path)
    m = a.motion
    times = _times(len(m.x), hz) if m is not None else []
    _pose(xf, a, times, grade)
    set_label(xf.GetPrim(), "car")
    if physics:
        _physics(xf.GetPrim(), c.mass)
    body = UsdGeom.Xform.Define(stage, f"{path}/Body")
    body.GetPrim().GetReferences().AddInternalReference(Sdf.Path(body_proto))
    body.GetPrim().SetInstanceable(True)
    pv = UsdGeom.PrimvarsAPI(body.GetPrim()).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                           UsdGeom.Tokens.constant)
    pv.Set(Vt.Vec3fArray([Gf.Vec3f(*a.color)]))
    paint = UsdGeom.PrimvarsAPI(body.GetPrim()).CreatePrimvar(car_models.PAINT_PRIMVAR, Sdf.ValueTypeNames.Float4,
                                                              UsdGeom.Tokens.constant)
    paint.Set(Gf.Vec4f(*a.color, 1.0))                   # textured paint: float4 into inputs:scale (rule 12e(2))
    for corner, (_, sy, steers) in WHEELS.items():
        axle = UsdGeom.Xform.Define(stage, f"{path}/Wheel_{corner}")
        axle.AddTranslateOp().Set(Gf.Vec3d(*wheel_position(c, corner)))
        if steers:
            op = axle.AddRotateZOp()
            if m is not None:
                steer = m.steer_left if sy > 0 else m.steer_right
                _sampled(op.GetAttr(), float(steer[0]), [float(v) for v in steer], times)
            else:
                op.Set(0.0)
        tyre = UsdGeom.Xform.Define(stage, f"{path}/Wheel_{corner}/Tyre")
        tyre.GetPrim().GetReferences().AddInternalReference(Sdf.Path(wheel_left if sy > 0 else wheel_right))
        tyre.GetPrim().SetInstanceable(True)
        spin = tyre.AddRotateYOp()                       # rolling forward (+X) turns the wheel about +Y
        if m is not None:
            _sampled(spin.GetAttr(), float(m.spin[corner][0]), [float(v) for v in m.spin[corner]], times)
        else:
            spin.Set(0.0)
    return xf


def _pivot(stage: Usd.Stage, path: str, a, times, pivot) -> None:
    """A skinned walker's body turns about its planted foot (people_models.pivot_offsets): its
    SkelRoot takes the offset, every frame, in the person's own frame. The person prim itself
    (collider, label, the manifest's keys) stays on the planned, collision-checked path."""
    frames, off = pivot
    th = np.radians(np.interp(frames, times, a.motion.heading))     # as USD interpolates rotateZ
    c, s = np.cos(th), np.sin(th)
    lx, ly = c * off[:, 0] + s * off[:, 1], -s * off[:, 0] + c * off[:, 1]     # world -> the person's frame
    op = UsdGeom.Xformable(stage.OverridePrim(f"{path}/{people_models.SKEL_ROOT}")).AddTranslateOp()
    _sampled(op.GetAttr(), Gf.Vec3d(float(lx[0]), float(ly[0]), 0.0),
             [Gf.Vec3d(float(u), float(v), 0.0) for u, v in zip(lx, ly)], [float(f) for f in frames])


def author_person(stage: Usd.Stage, path: str, a, protos: list[str], hz: float, physics: bool,
                  seed: int = 0, grade=None) -> UsdGeom.Xform:
    _group(stage, path)
    xf = UsdGeom.Xform.Define(stage, path)
    proto = people_models.pick(protos, seed, a.name)
    xf.GetPrim().GetReferences().AddInternalReference(Sdf.Path(proto))
    times = _times(len(a.motion.x), hz) if a.motion is not None else []
    if people_models.is_skinned(stage, proto):     # own skeleton and clip times: not instanceable
        if a.motion is not None:                   # (Isaac skins only non-instanced SkelRoots)
            b = people_models.built(proto)
            sched = people_models.author_walk(stage, path, b, a.motion.x, a.motion.y, hz, seed, a.name)
            _pivot(stage, path, a, times, people_models.pivot_offsets(
                people_models.foot_table(b), a.motion.x, a.motion.y, a.motion.heading, hz, sched, b.walk_tc,
                TIME_CODES_PER_SECOND))
    else:
        xf.GetPrim().SetInstanceable(True)
    _pose(xf, a, times, grade)
    set_label(xf.GetPrim(), "person")
    pv = UsdGeom.PrimvarsAPI(xf.GetPrim()).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                         UsdGeom.Tokens.constant)
    pv.Set(Vt.Vec3fArray([Gf.Vec3f(*a.color)]))
    if physics:
        _physics(xf.GetPrim(), PERSON_MASS)
    return xf


def author_agents(stage: Usd.Stage, kind: str, agents, params, prim_path, grade=None) -> int:
    """Every agent of `kind` (car | person) with its prototypes, standing on `grade` (the plan's
    grade stage; None: everything at z = 0); returns how many."""
    mine = [a for a in agents if a.kind == kind]
    if not mine:                                   # absent parts are not authored
        return 0
    hz, physics = params.sample_hz, bool(params.agent_physics)
    if kind == "car":
        protos = author_car_prototypes(stage, {a.car_class for a in mine})
        for a in mine:
            author_car(stage, prim_path(a.name), a, protos, hz, physics, params.seed, grade)
    else:
        protos = author_person_prototype(stage, bool(params.people_skinned))
        for a in mine:
            author_person(stage, prim_path(a.name), a, protos, hz, physics, params.seed, grade)
    return len(mine)


def time_range(params) -> tuple[float, float]:
    """Stage start and end time codes: the loop, at the stage's time codes per second."""
    return 0.0, params.loop_seconds * TIME_CODES_PER_SECOND
