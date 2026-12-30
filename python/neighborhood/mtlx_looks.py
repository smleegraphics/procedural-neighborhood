"""MaterialX surface materials, shared by ground, house walls and roofs, and roads
(docs/design/materialx-ground.md; probe: isaac-feature-probe/results/materialx, Dec 5).

One material per surface type. What varies per mesh rides on primvars the graph reads, so
Isaac compiles few materials (~77 s each to MDL on a cold open):

- `st`: the mesh's one texture coordinate set, in repeats of layer 0's tile, shifted by the
  owner's offset (write_st). Exactly one UV set, named st: Isaac 6.0 renders red for
  geompropvalue_vector2 reading any other name ("Cannot find cached identifier", probe m9), and
  Karma's texcoord node doesn't read st_0 (m18);
- `tint`: a constant colour4 the base colour is multiplied by.

Two graphs, by `shading` (LayoutParams.ground_shading):
- "minimal" (default): verified nodes only. Every layer samples image(st), so a second layer is
  used only if its tile matches layer 0's; no rotated sample. Two layers mix by slow noise.
- "full": layer k samples st x (tile_0 / tile_k) + a per-layer shift, and irregular sets add
  a second sample, rotate2d(st, ST2_ANGLE), mixed in by low-frequency world noise (breaks up the
  repeat; MaterialX 1.38 has no hex tiling). Its vector2 nodes were verified in Isaac session 4. Then x macro value noise x tint → base_color. Roughness: layer 0's map
remapped from its measured p2..p98 into the set's real-world range, x a milder macro noise
(blending two roughness samples needs `mix` float, untested in Isaac).

Relief (`normals`, LayoutParams.ground_normals, on by default: Sam, Dec 7): layer 0's NormalGL map,
sampled at st like its colour, through a tangent-space normalmap into standard_surface's normal.
Its two nodes compile in Isaac (probes m7, m16); the real-scene check is pending
(docs/ISAAC_NORMALS_CHECK.md), and the switch turns them off. dress_ground records it on /World
(NORMALS_KEY).
Green channel: MaterialX 1.38's normalmap builds the bitangent as cross(N, T) with T along +u
(stdlib genglsl/genosl mx_normalmap), so a map's green tilts the normal towards +v: OpenGL's
+Y-up convention, which NormalGL maps use (ambientCG and Poly Haven "nor_gl"). Checked in Karma by
tests/test_mtlx_looks.py's convention test and scripts/dev/normal_orientation.py (out/orient/).

Only nodes the probe rendered the same in Karma and Isaac are used (MTLX_NODES): Isaac has no
fallback for an unknown node (it renders red; Karma renders white), so mtlx_problems checks
every graph at export. Each material also carries a UsdPreviewSurface on outputs:surface (layer
0, tinted by nothing) for viewers without MaterialX, as the probe's materials did.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .texture_sets import TextureSet, luminance

# Nodes the MaterialX probe rendered identically in Karma (Houdini 20.5, MaterialX 1.38.10) and
# Isaac Sim 6.0 (luminance correlation 0.98). Anything else fails the export.
MTLX_NODES = frozenset({
    "ND_standard_surface_surfaceshader", "ND_image_color3", "ND_image_float",
    "ND_geompropvalue_vector2", "ND_geompropvalue_vector3", "ND_geompropvalue_color4",
    "ND_position_vector3", "ND_fractal3d_float", "ND_remap_float", "ND_clamp_float",
    "ND_mix_color3", "ND_multiply_float", "ND_multiply_color3", "ND_multiply_color3FA",
    "ND_multiply_vector3FA", "ND_convert_color4_color3", "ND_convert_vector3_color3",
    # Isaac session 4 (Dec 5): yards_st7 lawn and concrete compile, no red, match Karma (r 0.89,
    # 0.99); rotate2d turns UVs clockwise in both renderers (|diff| 0.0009 vs a cw reference).
    "ND_multiply_vector2", "ND_add_vector2", "ND_rotate2d_vector2",
    # Isaac session 3 (Dec 5, m15): geompropvalue_float on a vertex primvar compiles (12e(8));
    # the surroundings' haze weight (usd_author.author_hazed_material).
    "ND_geompropvalue_float",
    # The normal path (ground_normals): image_vector3 (raw) → normalmap → standard_surface normal
    # rendered with no red in Isaac (probe m7, sessions 3 and 4; m16 with a mix_vector3, session 4).
    # Real-scene check pending: docs/ISAAC_NORMALS_CHECK.md (bump direction, compile and frame time).
    "ND_image_vector3", "ND_normalmap",
    # The night pools' map lookup from world position (night_pools): rendered with no red in Isaac's
    # real seed-7 night scene (GPU session, Dec 8; docs/checks/ISAAC_NIGHT_CHECK.md).
    "ND_convert_vector3_vector2",
})
NORMAL_NODES = frozenset({"ND_image_vector3", "ND_normalmap"})   # what ground_normals adds to a graph
# Nodes awaiting an Isaac GPU run, each allowed only behind its own switch (recorded on /World):
# none now. (convert_vector3_vector2, the night pools' world-position lookup, passed on Dec 8.)
PENDING_NODES: frozenset[str] = frozenset()
POOLS_KEY = "night_pools"           # /World customData: whether the ground graphs read the night pool maps
PENDING_SWITCHES: dict[str, str] = {}
MINIMAL, FULL = "minimal", "full"
SHADING_KEY = "ground_shading"      # /World customData: which graph dress_ground built
NORMALS_KEY = "ground_normals"      # /World customData: whether its graphs read the normal maps
ST = "st"
PREVIEW_NODES = frozenset({"UsdPreviewSurface", "UsdUVTexture", "UsdPrimvarReader_float2",
                           "UsdPrimvarReader_float3"})   # displayColor, as the matte material (12e(5))

# Distinct MaterialX materials a scene may hold: Isaac compiles each ~77 s on a cold open (probe),
# so 24 is ~30 min, which Sam accepted (Dec 5) for yards (~9), houses and streets together; the
# warm Isaac image pre-compiles them.
MTLX_BUDGET = 24
TINT = "tint"
ST2_SCALE = 1.0           # second sample: same scale (a different blade size reads as blur), only turned
ST2_ANGLE = 37.0          # degrees the second sample turns (irregular sets only)


@dataclass(frozen=True)
class Noise:
    """World-space fractal noise remapped from [-spread, spread] to [lo, hi] and clamped: `freq`
    cycles per metre. fractal3d sits near 0 over most of its area, so a wide spread leaves a mask
    near its middle almost everywhere; a mask with a narrow spread is mostly 0 or 1 with short
    transitions."""
    freq: float
    lo: float
    hi: float
    octaves: int = 3
    spread: float = 0.6


# Blend masks are sharp (spread 0.08): averaging two unrelated samples 50/50 halves their detail
# (measured: a ±0.6 mask cut the lawn's fine contrast by 22%, Dec 5), so each spot shows one sample.
ANTI_TILE = Noise(1 / 9.0, 0.0, 1.0, spread=0.08)    # which of a layer's two samples shows (patches ~5-10 m)
LAYER_MIX = Noise(1 / 23.0, 0.0, 1.0, spread=0.08)   # which of two sets shows (patches ~10-25 m)
MACRO_VALUE = Noise(1 / 31.0, 0.88, 1.12)   # slow brightness drift across a lawn or drive
MACRO_ROUGH = Noise(1 / 17.0, 0.94, 1.06)


@dataclass(frozen=True)
class Layer:
    name: str               # texture set name (its folder under texture_root)
    tex: TextureSet


def layer_st(uv_m, tex: TextureSet, offset: tuple[float, float] = (0.0, 0.0),
             second: bool = False) -> Vt.Vec2fArray:
    """Texture coordinates for points at `uv_m` (metres in the surface's plane: world XY on the
    ground, planar uv on a wall): one repeat per tile, shifted by `offset` (in repeats). `second`
    turns them ST2_ANGLE degrees (and scales by ST2_SCALE, 1.0: a different blade or pebble size
    blended in reads as blur); the graphs now turn inside "full" instead (rotate2d).
    `uv_m`: any (n, 2) array-like (usd_looks.world_xy's array); one numpy pass, float64 → float32."""
    uv = np.asarray(uv_m, dtype=np.float64).reshape(-1, 2)
    if second:
        a = math.radians(ST2_ANGLE)
        uv = uv @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    k = ST2_SCALE if second else 1.0
    st = uv / (np.asarray(tex.tile, dtype=np.float64) * k) + np.asarray(offset, dtype=np.float64)
    return Vt.Vec2fArray.FromNumpy(st.astype(np.float32))


def write_st(prim: Usd.Prim, tex: TextureSet, uv_m, offset: tuple[float, float],
             interpolation: str = UsdGeom.Tokens.vertex) -> None:
    """The mesh's one UV set, `st`: `uv_m` in repeats of `tex` (layer 0), shifted by the owner's
    `offset`: one row per point (vertex) or per face corner (faceVarying). The graph derives every
    other sample from it."""
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(ST, Sdf.ValueTypeNames.TexCoord2fArray, interpolation).Set(
        layer_st(uv_m, tex, offset))


def layer_shift(k: int) -> tuple[float, float]:
    """The constant shift layer k's samples get in "full", so layers don't line up."""
    return (round(0.37 * k, 4), round(0.61 * k, 4))


def layer_colour(layers: list[Layer], k: int) -> tuple[float, float, float]:
    """What layer k's colour map is multiplied by: its mean lands on its own albedo (brightness,
    cited per set) in layer 0's hue (the set picked by eye as the surface's look). Layers of one
    material then differ only in detail, not in colour (Concrete046 is a warm tan photo, Concrete034
    grey; blended raw, a "full" walk read yellow). For layer 0 it is its scalar gain."""
    ref, t = layers[0].tex.mean, layers[k].tex
    chroma = [c / luminance(ref) for c in ref]
    return tuple(round(t.albedo * h / m, 5) for h, m in zip(chroma, t.mean))


def write_tint(prim: Usd.Prim, rgb: tuple[float, float, float], grime=None) -> None:
    """The mesh's tint, constant; or per point where `grime` (one value per point, 1 = clean)
    darkens it (a curb's water line, a gutter: curbs.PROFILES). Both are color4, which the
    graph's geompropvalue reads either way (Isaac session 3: color4 uniform and vertex)."""
    pv = UsdGeom.PrimvarsAPI(prim)
    if grime is None:
        pv.CreatePrimvar(TINT, Sdf.ValueTypeNames.Color4f, UsdGeom.Tokens.constant).Set(Gf.Vec4f(*rgb, 1.0))
        return
    g = np.asarray(grime, dtype=np.float32).reshape(-1, 1)
    rgba = np.hstack([g * np.asarray(rgb, dtype=np.float32), np.ones_like(g)])
    pv.CreatePrimvar(TINT, Sdf.ValueTypeNames.Color4fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec4fArray.FromNumpy(rgba))


def used_layers(layers: list[Layer], shading: str = MINIMAL) -> list[Layer]:
    """The layers a graph samples: in "minimal" only those tiled like layer 0 (they share st)."""
    return layers if shading == FULL else [L for L in layers if L.tex.tile == layers[0].tex.tile]


@dataclass(frozen=True)
class Pools:
    """The night pool maps (night.write_pools; repo paths under assets/) and their frame: world
    origin (bottom-left) and size, metres. `windows` may be None (the roads' map: no houses)."""
    fixtures: str
    windows: str | None
    origin: tuple[float, float]
    size: tuple[float, float]


POOLS_STREAM = "night"               # scene folder: assets/textures/night/


@dataclass(frozen=True)
class Wear:
    """A map-sized pair of grey multiplier maps (road_wear.WearMap) and how st reaches them."""
    value: str                       # repo paths under assets/
    rough: str
    scale: tuple[float, float]       # uv = st * scale + shift
    shift: tuple[float, float]
    lo: float                        # grey 0 → lo, 255 → hi
    hi: float
    crack: str | None = None         # where cracks show (grey 0..1, same footprint as value)
    crack_value: str | None = None   # the crack detail tile (road_cracks): value and roughness
    crack_rough: str | None = None   # multipliers, grey 0 → crack_lo, 255 → crack_hi
    crack_scale: tuple[float, float] = (1.0, 1.0)   # st * crack_scale = tile uv at the tile's drawn size
    crack_lo: float = 0.0
    crack_hi: float = 1.0
    # Reads of the tile (road_cracks.Sample): (size, angle deg, offset, noise freq, noise phase,
    # strength). Each reads at st * crack_scale / size, turned and shifted, shown where its own
    # world noise is on, up to `strength`.
    crack_samples: tuple = ((1.0, 0.0, (0.0, 0.0), 0.0, 0.0, 1.0),)


WEAR_STREAM = "roads"                # scene folder: assets/textures/roads/


def author_mtlx(stage: Usd.Stage, path: str, layers: list[Layer], texture_root: str, stream: str,
                shading: str = MINIMAL, wear: Wear | None = None, normals: bool = False,
                pools: Pools | None = None) -> UsdShade.Material:
    """A MaterialX standard_surface at `path` (plus a UsdPreviewSurface for other viewers) for one
    surface type, reading layers' st primvars and the mesh's tint. Records its texture files for
    copy_assets and references them at their repo path (localize_layers fixes them on export).
    `wear`: multiply base colour and roughness by a map-sized pair of grey maps (the road's
    wheel paths and patches), read at st * scale + shift with the same verified nodes; and, where
    its crack mask says, by the crack tile: each of wear.crack_samples reads it at its own size,
    turn and shift, and contributes 1 + (c - 1) * mask * its noise; the reads multiply. Built from
    remap, multiply, rotate2d and fractal3d alone (no add-float or mix node needed), one texture.
    `normals`: layer 0's NormalGL map → normalmap (its set's normal_scale) → the surface's normal
    (the caller records the switch on /World, NORMALS_KEY). Layer 0 only, unturned:
    a second layer or the turned sample would need mix_vector3 too, and both are irregular sets
    (grass, asphalt, concrete) whose bumps have no direction to mismatch. Wear leaves it alone.
    `pools` (night_pools): emission = base colour x the pool maps' illuminance x their levels (the
    /World primvars environment.usda sets; 0 by day): what the ground reflects of the lamps
    night.py fakes. The maps are read at world position (PENDING_NODES)."""
    from .scene_assets import SCENE_ASSETS, record_assets, repo_ref
    if not 1 <= len(layers) <= 2:
        raise ValueError(f"a material blends one or two layers, got {len(layers)}")
    if shading not in (MINIMAL, FULL):
        raise ValueError(f"shading is {MINIMAL!r} or {FULL!r}, got {shading!r}")
    layers = used_layers(layers, shading)
    files = {}
    for L in layers:
        for f in (L.tex.color, L.tex.normal, L.tex.rough):
            files[f"{SCENE_ASSETS}/textures/{stream}/{L.name}/{f}"] = f"{texture_root}/{L.name}/{f}"
    if wear is not None:
        for f in (wear.value, wear.rough, wear.crack, wear.crack_value, wear.crack_rough):
            if f is None:
                continue
            files[f"{SCENE_ASSETS}/textures/{WEAR_STREAM}/{f.rsplit('/', 1)[-1]}"] = f
    if pools is not None:
        for f in (pools.fixtures, pools.windows):
            if f:
                files[f"{SCENE_ASSETS}/textures/{POOLS_STREAM}/{f.rsplit('/', 1)[-1]}"] = f
    record_assets(stage, files)

    mat = UsdShade.Material.Define(stage, path)
    n = [0]

    def node(kind: str, name: str | None = None) -> UsdShade.Shader:
        n[0] += 1
        sh = UsdShade.Shader.Define(stage, f"{path}/{name or kind.removeprefix('ND_')}_{n[0]}")
        sh.CreateIdAttr(kind)
        return sh

    def out(sh, t):
        return sh.CreateOutput("out", t)

    def connect(sh, name, t, src):
        sh.CreateInput(name, t).ConnectToSource(src)

    def image(L: Layer, file: str, st, color: bool):
        sh = node("ND_image_color3" if color else "ND_image_float", "img")
        a = sh.CreateInput("file", Sdf.ValueTypeNames.Asset)
        a.Set(repo_ref(f"{texture_root}/{L.name}/{file}"))
        a.GetAttr().SetColorSpace("srgb_texture" if color else "raw")
        connect(sh, "texcoord", Sdf.ValueTypeNames.Float2, st)
        sh.CreateInput("uaddressmode", Sdf.ValueTypeNames.String).Set("periodic")
        sh.CreateInput("vaddressmode", Sdf.ValueTypeNames.String).Set("periodic")
        return out(sh, Sdf.ValueTypeNames.Color3f if color else Sdf.ValueTypeNames.Float)

    def st(name):
        sh = node("ND_geompropvalue_vector2", "st")
        sh.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(name)
        return out(sh, Sdf.ValueTypeNames.Float2)

    def vec2(kind, name, src, value):
        sh = node(kind, name)
        connect(sh, "in1", Sdf.ValueTypeNames.Float2, src)
        sh.CreateInput("in2", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*value))
        return out(sh, Sdf.ValueTypeNames.Float2)

    base_st = st(ST)

    def coords(k: int, L: Layer):
        """Layer k's texture coordinates: st itself ("minimal"), or st rescaled to its own tile
        and shifted ("full")."""
        if shading == MINIMAL or k == 0:
            return base_st
        (t0u, t0v), (tu, tv) = layers[0].tex.tile, L.tex.tile
        c = base_st if (t0u, t0v) == (tu, tv) else vec2("ND_multiply_vector2", "tile_ratio", base_st, (t0u / tu, t0v / tv))
        return vec2("ND_add_vector2", "layer_shift", c, layer_shift(k))

    def turned(c):
        sh = node("ND_rotate2d_vector2", "turn")
        connect(sh, "in", Sdf.ValueTypeNames.Float2, c)
        sh.CreateInput("amount", Sdf.ValueTypeNames.Float).Set(ST2_ANGLE)
        return out(sh, Sdf.ValueTypeNames.Float2)

    p = node("ND_position_vector3", "pos")
    p.CreateInput("space", Sdf.ValueTypeNames.String).Set("world")
    pos = out(p, Sdf.ValueTypeNames.Float3)

    def noise(spec: Noise, phase: float):
        """fractal3d(world position * freq + phase) remapped from [-spread, spread] to [lo, hi], clamped.
        The phase is folded into a scale (no add node in the tested list): different freqs and
        phases decorrelate the noises."""
        sc = node("ND_multiply_vector3FA", "noise_scale")
        connect(sc, "in1", Sdf.ValueTypeNames.Float3, pos)
        sc.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(spec.freq * (1.0 + phase))
        fr = node("ND_fractal3d_float", "noise")
        fr.CreateInput("amplitude", Sdf.ValueTypeNames.Float).Set(1.0)
        fr.CreateInput("octaves", Sdf.ValueTypeNames.Int).Set(spec.octaves)
        connect(fr, "position", Sdf.ValueTypeNames.Float3, out(sc, Sdf.ValueTypeNames.Float3))
        rm = node("ND_remap_float", "noise_remap")
        connect(rm, "in", Sdf.ValueTypeNames.Float, out(fr, Sdf.ValueTypeNames.Float))
        for k, v in (("inlow", -spec.spread), ("inhigh", spec.spread), ("outlow", spec.lo), ("outhigh", spec.hi)):
            rm.CreateInput(k, Sdf.ValueTypeNames.Float).Set(v)
        cl = node("ND_clamp_float", "noise_clamp")
        connect(cl, "in", Sdf.ValueTypeNames.Float, out(rm, Sdf.ValueTypeNames.Float))
        cl.CreateInput("low", Sdf.ValueTypeNames.Float).Set(min(spec.lo, spec.hi))
        cl.CreateInput("high", Sdf.ValueTypeNames.Float).Set(max(spec.lo, spec.hi))
        return out(cl, Sdf.ValueTypeNames.Float)

    def mix(bg, fg, m):
        sh = node("ND_mix_color3", "mix")
        connect(sh, "bg", Sdf.ValueTypeNames.Color3f, bg)
        connect(sh, "fg", Sdf.ValueTypeNames.Color3f, fg)
        connect(sh, "mix", Sdf.ValueTypeNames.Float, m)
        return out(sh, Sdf.ValueTypeNames.Color3f)

    colors = []
    for k, L in enumerate(layers):
        tc = coords(k, L)
        c = image(L, L.tex.color, tc, True)
        if shading == FULL and L.tex.irregular:
            c = mix(c, image(L, L.tex.color, turned(tc), True), noise(ANTI_TILE, 0.17 * k))
        cal = node("ND_multiply_color3", "albedo")        # → its albedo, in layer 0's hue
        connect(cal, "in1", Sdf.ValueTypeNames.Color3f, c)
        cal.CreateInput("in2", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*layer_colour(layers, k)))
        colors.append(out(cal, Sdf.ValueTypeNames.Color3f))
    layer_mask = noise(LAYER_MIX, 0.0) if len(colors) > 1 else None
    color = colors[0] if layer_mask is None else mix(colors[0], colors[1], layer_mask)

    macro = node("ND_multiply_color3FA", "macro")
    connect(macro, "in1", Sdf.ValueTypeNames.Color3f, color)
    connect(macro, "in2", Sdf.ValueTypeNames.Float, noise(MACRO_VALUE, 0.31))
    tint = node("ND_geompropvalue_color4", "tint")
    tint.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(TINT)
    tint.CreateInput("default", Sdf.ValueTypeNames.Color4f).Set(Gf.Vec4f(1, 1, 1, 1))
    tint3 = node("ND_convert_color4_color3", "tint_rgb")
    connect(tint3, "in", Sdf.ValueTypeNames.Color4f, out(tint, Sdf.ValueTypeNames.Color4f))
    tinted = node("ND_multiply_color3", "tinted")
    connect(tinted, "in1", Sdf.ValueTypeNames.Color3f, out(macro, Sdf.ValueTypeNames.Color3f))
    connect(tinted, "in2", Sdf.ValueTypeNames.Color3f, out(tint3, Sdf.ValueTypeNames.Color3f))

    L0 = layers[0]
    rough = node("ND_remap_float", "rough_remap")        # map p2..p98 → real-world lo..hi
    connect(rough, "in", Sdf.ValueTypeNames.Float, image(L0, L0.tex.rough, base_st, False))
    (lo, hi), (p0, p1) = L0.tex.roughness, L0.tex.rough_map
    flat = p1 - p0 < 0.02
    for k, v in (("inlow", p0), ("inhigh", p1 if not flat else p0 + 1.0),
                 ("outlow", lo if not flat else (lo + hi) / 2), ("outhigh", hi if not flat else (lo + hi) / 2)):
        rough.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    rmac = node("ND_multiply_float", "rough_macro")
    connect(rmac, "in1", Sdf.ValueTypeNames.Float, out(rough, Sdf.ValueTypeNames.Float))
    connect(rmac, "in2", Sdf.ValueTypeNames.Float, noise(MACRO_ROUGH, 0.53))
    base = out(tinted, Sdf.ValueTypeNames.Color3f)
    rough_out = out(rmac, Sdf.ValueTypeNames.Float)
    if wear is not None:
        wuv = vec2("ND_add_vector2", "wear_shift", vec2("ND_multiply_vector2", "wear_scale", base_st, wear.scale), wear.shift)

        def grey(file, tc, default, address, name="wear_img"):
            img = node("ND_image_float", name)
            a = img.CreateInput("file", Sdf.ValueTypeNames.Asset)
            a.Set(repo_ref(file))
            a.GetAttr().SetColorSpace("raw")
            connect(img, "texcoord", Sdf.ValueTypeNames.Float2, tc)
            img.CreateInput("default", Sdf.ValueTypeNames.Float).Set(default)
            for k in ("uaddressmode", "vaddressmode"):
                img.CreateInput(k, Sdf.ValueTypeNames.String).Set(address)
            return out(img, Sdf.ValueTypeNames.Float)

        def remap(src, lo, hi, name):
            rm = node("ND_remap_float", name)
            connect(rm, "in", Sdf.ValueTypeNames.Float, src)
            for k, v in (("inlow", 0.0), ("inhigh", 1.0), ("outlow", lo), ("outhigh", hi)):
                rm.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
            return out(rm, Sdf.ValueTypeNames.Float)

        def times(a, b, name):
            sh = node("ND_multiply_float", name)
            connect(sh, "in1", Sdf.ValueTypeNames.Float, a)
            connect(sh, "in2", Sdf.ValueTypeNames.Float, b)
            return out(sh, Sdf.ValueTypeNames.Float)

        cracked = None
        if wear.crack is not None:
            cmask = grey(wear.crack, wuv, 0.0, "clamp", "crack_mask")
            reads = []
            for size, angle, offset, freq, phase, strength in wear.crack_samples:
                c = vec2("ND_multiply_vector2", "crack_scale", base_st,
                         tuple(round(k / size, 9) for k in wear.crack_scale))
                if angle:
                    rot = node("ND_rotate2d_vector2", "crack_turn")
                    connect(rot, "in", Sdf.ValueTypeNames.Float2, c)
                    rot.CreateInput("amount", Sdf.ValueTypeNames.Float).Set(float(angle))
                    c = out(rot, Sdf.ValueTypeNames.Float2)
                if any(offset):
                    c = vec2("ND_add_vector2", "crack_shift", c, offset)
                m = cmask if not freq else times(cmask, noise(Noise(freq, 0.0, strength, octaves=2, spread=0.15), phase), "crack_where")
                reads.append((c, m))

            def cracked(file):        # product over reads of 1 + (c - 1) * mask_k, c the tile's multiplier
                total = None
                for c, m in reads:
                    c1 = remap(grey(file, c, (1.0 - wear.crack_lo) / (wear.crack_hi - wear.crack_lo), "periodic", "crack_img"),
                               wear.crack_lo - 1.0, wear.crack_hi - 1.0, "crack_remap")
                    f = remap(times(c1, m, "crack_masked"), 1.0, 2.0, "crack_plus_one")
                    total = f if total is None else times(total, f, "crack_product")
                return total

        def worn(file, crack_file=None):
            m = remap(grey(file, wuv, (1.0 - wear.lo) / (wear.hi - wear.lo), "clamp"), wear.lo, wear.hi, "wear_remap")
            return m if cracked is None or crack_file is None else times(m, cracked(crack_file), "wear_cracked")

        wc = node("ND_multiply_color3FA", "wear_value")
        connect(wc, "in1", Sdf.ValueTypeNames.Color3f, base)
        connect(wc, "in2", Sdf.ValueTypeNames.Float, worn(wear.value, wear.crack_value))
        base = out(wc, Sdf.ValueTypeNames.Color3f)
        wr = node("ND_multiply_float", "wear_rough")
        connect(wr, "in1", Sdf.ValueTypeNames.Float, rough_out)
        connect(wr, "in2", Sdf.ValueTypeNames.Float, worn(wear.rough, wear.crack_rough))
        rough_out = out(wr, Sdf.ValueTypeNames.Float)
    rclamp = node("ND_clamp_float", "rough_clamp")
    connect(rclamp, "in", Sdf.ValueTypeNames.Float, rough_out)
    rclamp.CreateInput("low", Sdf.ValueTypeNames.Float).Set(0.0)
    rclamp.CreateInput("high", Sdf.ValueTypeNames.Float).Set(1.0)

    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("ND_standard_surface_surfaceshader")
    surf.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.5)
    connect(surf, "base_color", Sdf.ValueTypeNames.Color3f, base)
    connect(surf, "specular_roughness", Sdf.ValueTypeNames.Float, out(rclamp, Sdf.ValueTypeNames.Float))
    if normals:
        nimg = node("ND_image_vector3", "nrm")
        a = nimg.CreateInput("file", Sdf.ValueTypeNames.Asset)
        a.Set(repo_ref(f"{texture_root}/{L0.name}/{L0.tex.normal}"))
        a.GetAttr().SetColorSpace("raw")            # encoded vectors, not colour
        connect(nimg, "texcoord", Sdf.ValueTypeNames.Float2, base_st)
        for k in ("uaddressmode", "vaddressmode"):
            nimg.CreateInput(k, Sdf.ValueTypeNames.String).Set("periodic")
        nmap = node("ND_normalmap", "normalmap")    # tangent space (its default); tangent frame from st
        connect(nmap, "in", Sdf.ValueTypeNames.Float3, out(nimg, Sdf.ValueTypeNames.Float3))
        nmap.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(float(L0.tex.normal_scale))
        connect(surf, "normal", Sdf.ValueTypeNames.Float3, out(nmap, Sdf.ValueTypeNames.Float3))
    if pools is not None:
        from .night_usd import geomprop_float
        cv = node("ND_convert_vector3_vector2", "pool_xy")
        connect(cv, "in", Sdf.ValueTypeNames.Float3, pos)
        (x0, y0), (w, h) = pools.origin, pools.size
        puv = vec2("ND_add_vector2", "pool_shift",
                   vec2("ND_multiply_vector2", "pool_scale", out(cv, Sdf.ValueTypeNames.Float2), (1.0 / w, 1.0 / h)),
                   (-x0 / w, -y0 / h))

        def pool(file, level):
            img = node("ND_image_color3", "pool_img")
            a = img.CreateInput("file", Sdf.ValueTypeNames.Asset)
            a.Set(repo_ref(file))
            a.GetAttr().SetColorSpace("srgb_texture")
            connect(img, "texcoord", Sdf.ValueTypeNames.Float2, puv)
            for k in ("uaddressmode", "vaddressmode"):
                img.CreateInput(k, Sdf.ValueTypeNames.String).Set("clamp")
            sc = node("ND_multiply_color3FA", "pool_level")
            connect(sc, "in1", Sdf.ValueTypeNames.Color3f, out(img, Sdf.ValueTypeNames.Color3f))
            n[0] += 1
            connect(sc, "in2", Sdf.ValueTypeNames.Float, geomprop_float(stage, path, level, 0.0, f"{level}_{n[0]}"))
            return out(sc, Sdf.ValueTypeNames.Color3f)

        light = pool(pools.fixtures, "night_pool_fixtures")
        if pools.windows:                   # sum = 2 x their average (no add_color3 in the tested list)
            both = node("ND_mix_color3", "pool_sum")
            connect(both, "bg", Sdf.ValueTypeNames.Color3f, light)
            connect(both, "fg", Sdf.ValueTypeNames.Color3f, pool(pools.windows, "night_pool_windows"))
            both.CreateInput("mix", Sdf.ValueTypeNames.Float).Set(0.5)
            dbl = node("ND_multiply_color3FA", "pool_twice")
            connect(dbl, "in1", Sdf.ValueTypeNames.Color3f, out(both, Sdf.ValueTypeNames.Color3f))
            dbl.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(2.0)
            light = out(dbl, Sdf.ValueTypeNames.Color3f)
        lit = node("ND_multiply_color3", "pool_reflected")      # albedo x E / π (the levels carry 1/π)
        connect(lit, "in1", Sdf.ValueTypeNames.Color3f, base)
        connect(lit, "in2", Sdf.ValueTypeNames.Color3f, light)
        surf.CreateInput("emission", Sdf.ValueTypeNames.Float).Set(1.0)
        connect(surf, "emission_color", Sdf.ValueTypeNames.Color3f, out(lit, Sdf.ValueTypeNames.Color3f))
    mat.CreateOutput("mtlx:surface", Sdf.ValueTypeNames.Token).ConnectToSource(surf.CreateOutput("out", Sdf.ValueTypeNames.Token))

    _preview(stage, path, L0, texture_root)
    return mat


def _preview(stage: Usd.Stage, path: str, L: Layer, texture_root: str) -> None:
    """UsdPreviewSurface on outputs:surface (layer 0's colour and remapped roughness, st), for
    viewers without MaterialX. Not a fallback: Isaac and Karma use outputs:mtlx:surface."""
    from .scene_assets import repo_ref
    from .usd_looks import roughness_remap
    mat = UsdShade.Material(stage.GetPrimAtPath(path))
    reader = UsdShade.Shader.Define(stage, f"{path}/Preview_st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(ST)
    st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def tex(name, file, cs):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(repo_ref(f"{texture_root}/{L.name}/{file}"))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        return t

    s = UsdShade.Shader.Define(stage, f"{path}/Preview")
    s.CreateIdAttr("UsdPreviewSurface")
    col = tex("Preview_color", L.tex.color, "sRGB")
    g = round(L.tex.gain, 5)                      # layer 0's calibration, as in the MaterialX graph
    col.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(g, g, g, 1))
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        col.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    r = tex("Preview_rough", L.tex.rough, "raw")
    k, c = roughness_remap(L.tex)
    r.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(k, k, k, 1))
    r.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(c, c, c, 0))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r.CreateOutput("r", Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))


def switched_on(stage: Usd.Stage) -> frozenset[str]:
    """The pending nodes whose switch the scene recorded on /World as on (PENDING_SWITCHES)."""
    world = stage.GetPrimAtPath("/World")
    data = world.GetCustomData() if world else {}
    return frozenset(n for n, key in PENDING_SWITCHES.items() if n in PENDING_NODES and data.get(key))


def mtlx_problems(stage: Usd.Stage, budget: int | None = None, pending: bool = False) -> list[str]:
    """Every shader in a MaterialX material uses a tested node (or a pending one, if `pending`,
    or if its own switch is recorded on /World: switched_on); at most `budget` such materials;
    every geompropvalue_vector2 reads `st`."""
    allowed = MTLX_NODES | PREVIEW_NODES | (PENDING_NODES if pending else switched_on(stage))
    problems, count = [], 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        if not mat.GetOutput("mtlx:surface"):
            continue
        count += 1
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdShade.Shader):
                ident = UsdShade.Shader(child).GetIdAttr().Get()
                if ident not in allowed:
                    problems.append(f"{child.GetPath()}: node {ident} isn't in the tested MaterialX list")
                elif ident == "ND_geompropvalue_vector2" and \
                        UsdShade.Shader(child).GetInput("geomprop").Get() != ST:
                    problems.append(f"{child.GetPath()}: reads UV set "
                                    f"{UsdShade.Shader(child).GetInput('geomprop').Get()!r}; Isaac reads only {ST!r}")
    # Mesh side: every mesh bound to a MaterialX material carries exactly one UV set, named st
    # (Isaac reads only st; Houdini's GL viewport draws nothing past 2 UV sets), or none if
    # its graph reads no UVs (the surroundings' haze).
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat or not mat.GetOutput("mtlx:surface"):
            continue
        uvs = sorted(pv.GetPrimvarName() for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars()
                     if pv.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array))
        reads_uv = any(UsdShade.Shader(c).GetIdAttr().Get() == "ND_geompropvalue_vector2"
                       for c in Usd.PrimRange(mat.GetPrim()) if c.IsA(UsdShade.Shader))
        if uvs != [ST] and (uvs or reads_uv):
            problems.append(f"{prim.GetPath()}: UV sets {uvs}; a MaterialX mesh needs one, named {ST!r}"
                            f"{'' if reads_uv else ', or none'}")
    if budget is not None and count > budget:
        problems.append(f"{count} MaterialX materials, budget {budget} (Isaac compiles each ~77 s cold)")
    return problems
