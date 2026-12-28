"""Build assets/plants/ (garden shrubs, perennials and flowers) from the downloads.

    ../hython-v2-yards.sh scripts/build/build_plants.py [--downloads ../downloads] [--only rose lupine ...]

Re-runnable: each run rewrites the kinds it builds and the library (rows of kinds not rebuilt are
kept). hython for PolyReduce (the triangle budget); the rest is tested Python in
neighborhood.plant_models. The downloads are untrusted data: only parsed (glTF through
neighborhood.gltf_mesh, images through PIL), never run.

Per kind: the kept mesh nodes, grouped into plants by footprint; up to three plants (shortest,
median, tallest); alpha leaves cut to their outline (opaque); each plant stood on z = 0, centred
on its stem, scaled into the kind's real height, reduced to its budget; written as
<variant>/<variant>.usda (Looks) + geom.usdc, UsdPreviewSurface with the colour texture, no
collider (plants are unlabelled filler; cars and people never stand in a bed).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from neighborhood import gltf_mesh
from neighborhood import plant_models as pm
from neighborhood.prop_usd import MatSpec, MeshData, _material, _safe, _stage

import hou
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / pm.LIBRARY_DIR
MAX_TEX = 512                 # a garden plant is a few hundred pixels on screen at most
ROOT = "Plant"
CUT_HEADROOM = 4              # cut cards may have this many times the budget before PolyReduce
MIN_CUT_PX = 32


def _texture(src: str, dest: Path) -> None:
    """The colour texture, RGB (the alpha went into the cut), at most MAX_TEX square."""
    img = Image.open(src)
    img.load()
    img = img.convert("RGB")
    if max(img.size) > MAX_TEX:
        img = img.resize((MAX_TEX, MAX_TEX), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)


def _mask(src: str, cutoff: float, px: int) -> np.ndarray:
    a = Image.open(src).convert("RGBA").getchannel("A").resize((px, px), Image.BILINEAR)
    return np.asarray(a, float) / 255.0 > cutoff


def reduce(parts: list[MeshData], budget: int) -> list[MeshData]:
    """All parts reduced together to `budget` triangles, shared by visible area (pm.share_budget:
    a lupine's petals are most of its source triangles but its leaves most of what is seen), uv
    and normals carried as point attributes."""
    total = sum(len(p.tris) for p in parts)
    if total <= budget:
        return parts
    shares = pm.share_budget([len(p.tris) for p in parts], [_area(p) for p in parts], budget)
    out = []
    for p, keep in zip(parts, shares):
        if keep >= len(p.tris):
            out.append(p)
            continue
        geo = hou.Geometry()
        uv_a = geo.addAttrib(hou.attribType.Point, "uv", (0.0, 0.0, 0.0))
        geo.addAttrib(hou.attribType.Point, "N", (0.0, 0.0, 1.0))
        pts = geo.createPoints([tuple(map(float, q)) for q in p.points])
        if p.uv is not None:
            geo.setPointFloatAttribValues("uv", [c for u in p.uv for c in (float(u[0]), float(u[1]), 0.0)])
        if p.normals is not None:
            geo.setPointFloatAttribValues("N", [float(c) for c in p.normals.reshape(-1)])
        geo.createPolygons([tuple(int(i) for i in t) for t in p.tris])
        red = hou.Geometry()
        verb = hou.sopNodeTypeCategory().nodeVerb("polyreduce::2.0")
        verb.setParms({"target": 2, "finalcount": int(keep)})     # target 2: output polygon count
        verb.execute(red, [geo])
        P = np.array(red.pointFloatAttribValues("P")).reshape(-1, 3)
        uv = np.array(red.pointFloatAttribValues("uv")).reshape(-1, 3)[:, :2] if p.uv is not None else None
        N = np.array(red.pointFloatAttribValues("N")).reshape(-1, 3) if p.normals is not None else None
        tris = np.array([[v.point().number() for v in prim.vertices()] for prim in red.prims()
                         if len(prim.vertices()) == 3], int).reshape(-1, 3)
        out.append(MeshData(p.material, P, tris, uv, N))
    return out


def _cut_resolution(meshes, k: pm.Kind) -> int:
    """The finest alpha-mask resolution (k.alpha_tex_px, halving) whose cut cards stay within
    CUT_HEADROOM x the kind's budget, so PolyReduce trims the outlines instead of erasing leaves
    (at 512 px a rose cut to 736k triangles; reduced 370:1 it lost its leaves). Counted on the
    cards alone, at each resolution, coarsest kept if none fits."""
    px = k.alpha_tex_px
    while True:
        n = 0
        for m in meshes:
            mat = m.material
            if mat.alpha_mode != "OPAQUE" and mat.color_texture and m.uv is not None:
                outline = pm.mask_outline(_mask(mat.color_texture, mat.alpha_cutoff, px))
                uv = np.column_stack([m.uv[:, 0], 1.0 - m.uv[:, 1]])
                n += len(pm.clip_cards(m.points, uv, m.tris, outline)[2])
            else:
                n += len(m.tris)
        if n <= CUT_HEADROOM * k.budget or px <= MIN_CUT_PX:
            return px
        px //= 2


def _leaf(meshes, k: pm.Kind, centre: np.ndarray, s: float) -> float:
    """Typical leaf size of the plant as modelled: cards cut at full mask resolution (the shipped
    cut may be coarser to meet the budget, which merges leaves), scaled like the variant."""
    pts_all, tris_all, off = [], [], 0
    for m in meshes:
        mat = m.material
        pts, tris = gltf_mesh.to_zup(m.points), m.tris
        if mat.alpha_mode != "OPAQUE" and mat.color_texture and m.uv is not None:
            uv = np.column_stack([m.uv[:, 0], 1.0 - m.uv[:, 1]])
            pts, _, tris, _ = pm.clip_cards(pts, uv, tris, pm.mask_outline(_mask(mat.color_texture, mat.alpha_cutoff,
                                                                                 k.alpha_tex_px)))
        pts_all.append((pts - centre) * s)
        tris_all.append(tris + off)
        off += len(pts)
    return pm.leaf_size(np.concatenate(pts_all), np.concatenate(tris_all))


def _srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


def _seen_colours(parts: list[MeshData], spec: MatSpec, tex: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """Linear colour where each triangle of a material sits (its texture at the triangle's UV
    centroid, times the colour factor), and the triangles' areas: what the renderer shows."""
    rgb, area = [], []
    img = None if tex is None else _srgb_to_lin(np.asarray(Image.open(tex).convert("RGB"), float) / 255.0)
    for p in parts:
        v = p.points[p.tris]
        area.append(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1))
        if img is not None and p.uv is not None:
            uv = p.uv[p.tris].mean(1) % 1.0
            h, w = img.shape[:2]
            c = img[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        else:
            c = np.ones((len(p.tris), 3))
        rgb.append(c * np.array(spec.color))
    return np.concatenate(rgb), np.concatenate(area)


def fit_albedo(parts: list[MeshData], mats: dict[str, MatSpec], d: Path) -> tuple[dict[str, MatSpec], tuple]:
    """Each material brought into the plausible albedo band (pm.albedo_fit on what is seen): the
    texture rewritten in linear space, or the colour factor changed. Returns the specs and the
    (name, luminance, weakest channel) record, measured after the fit."""
    out, rec = dict(mats), []
    for name in sorted(mats):
        spec = mats[name]
        mine = [p for p in parts if p.material == name]
        tex = d / spec.color_tex if spec.color_tex else None
        rgb, area = _seen_colours(mine, spec, tex)
        t, k = pm.albedo_fit((rgb * area[:, None]).sum(0) / area.sum())
        if (t, k) != (0.0, 1.0):
            if tex is not None:
                img = _srgb_to_lin(np.asarray(Image.open(tex).convert("RGB"), float) / 255.0)
                img = pm.apply_albedo(img, t, k)
                Image.fromarray(np.round(_lin_to_srgb(img) * 255).clip(0, 255).astype(np.uint8)).save(tex)
            else:
                out[name] = MatSpec(**{**spec.__dict__, "color": tuple(float(x) for x in pm.apply_albedo(spec.color, t, k))})
            print(f"  albedo fit {name}: desaturate {t:.2f}, scale {k:.2f}")
        rgb, area = _seen_colours(mine, out[name], tex)
        mean = (rgb * area[:, None]).sum(0) / area.sum()
        rec.append((name, round(float(mean @ pm.LUMA), 4), round(float(mean.min()), 4)))
    return out, tuple(rec)


def _area(p: MeshData) -> float:
    v = p.points[p.tris]
    return float(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum())


def _merged(parts: list[MeshData]) -> tuple[np.ndarray, np.ndarray]:
    """All parts' points and triangles as one mesh (triangles re-indexed)."""
    offs = np.cumsum([0] + [len(p.points) for p in parts[:-1]])
    return (np.concatenate([p.points for p in parts]),
            np.concatenate([p.tris + o for p, o in zip(parts, offs)]).astype(int))


def write_variant(name: str, parts: list[MeshData], mats: dict[str, MatSpec]) -> None:
    d = OUT / name
    geom = _stage(d / "geom.usdc")
    root = UsdGeom.Xform.Define(geom, f"/{ROOT}")
    geom.SetDefaultPrim(root.GetPrim())
    for i, m in enumerate(parts):
        mesh = UsdGeom.Mesh.Define(geom, f"/{ROOT}/{_safe(m.material)}_{i}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.tris), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.tris.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)                        # leaves are single sheets
        mesh.CreateExtentAttr([Gf.Vec3f(*m.points.min(0).tolist()), Gf.Vec3f(*m.points.max(0).tolist())])
        if m.normals is not None:
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(m.normals.astype(np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if m.uv is not None:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex) \
                .Set(Vt.Vec2fArray.FromNumpy(m.uv.astype(np.float32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(f"/{ROOT}/Looks/{_safe(m.material)}")])
    geom.Save()
    iface = _stage(d / f"{name}.usda")
    root = UsdGeom.Xform.Define(iface, f"/{ROOT}")
    iface.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetPayloads().AddPayload("./geom.usdc", f"/{ROOT}")
    UsdGeom.Scope.Define(iface, f"/{ROOT}/Looks")
    for mname in sorted({m.material for m in parts}):
        _material(iface, f"/{ROOT}/Looks/{_safe(mname)}", mats[mname])
    iface.Save()


def build_kind(k: pm.Kind, downloads: Path, tmp: Path) -> list[pm.Variant]:
    src = downloads / k.source
    allm = gltf_mesh.read(src, include=lambda n: pm.keeps(k, n), image_dir=tmp / src.stem)
    if not allm:
        raise RuntimeError(f"{k.name}: nothing kept in {src}")
    nodes = sorted({n for m in allm for n in m.nodes})
    boxes = {}
    for n in nodes:
        pts = np.concatenate([gltf_mesh.to_zup(m.points) for m in gltf_mesh.read(src, include=lambda x, n=n: x == n,
                                                                                 image_dir=tmp / src.stem)])
        boxes[n] = (pts.min(0), pts.max(0))
    groups = pm.plants(boxes)
    heights = [max(boxes[n][1][2] for n in g) - min(boxes[n][0][2] for n in g) for g in groups]
    s = pm.unit_scale(heights, k.height)
    fit = pm.in_band(heights, s, k.height)
    if not fit:
        raise RuntimeError(f"{k.name}: no plant of {src.name} is {k.height} m tall at scale {s:.3f} ({heights})")
    out = []
    for vi, gi in enumerate(fit[i] for i in pm.pick_plants([heights[j] for j in fit])):
        group = set(groups[gi])
        meshes = gltf_mesh.read(src, include=lambda n: n in group, image_dir=tmp / src.stem)
        name = f"{k.name}_v{vi}"
        if (OUT / name).exists():
            shutil.rmtree(OUT / name)
        tex_dir = OUT / name / "tex"
        parts, mats = [], {}
        cut_px = _cut_resolution(meshes, k)
        for m in meshes:
            mat = m.material
            pts = gltf_mesh.to_zup(m.points)
            nrm = None if m.normals is None else gltf_mesh.to_zup(m.normals)
            uv = None if m.uv is None else np.column_stack([m.uv[:, 0], 1.0 - m.uv[:, 1]])
            tris = m.tris
            if mat.alpha_mode != "OPAQUE" and mat.color_texture and uv is not None:
                outline = pm.mask_outline(_mask(mat.color_texture, mat.alpha_cutoff, cut_px))
                pts, uv, tris, nrm = pm.clip_cards(pts, uv, tris, outline, nrm)
            if not len(tris):
                continue
            key = mat.name
            parts.append(MeshData(key, pts, tris, uv, nrm))
            if key not in mats:
                spec = dict(color=tuple(mat.base_color[:3]), roughness=max(mat.roughness, 0.6), metallic=0.0)
                if mat.color_texture and uv is not None:
                    f = tex_dir / f"{_safe(key)}.png"
                    _texture(mat.color_texture, f)
                    spec["color_tex"] = f"./tex/{f.name}"
                mats[key] = MatSpec(**spec)
        allp = np.concatenate([p.points for p in parts])
        base = allp[allp[:, 2] <= allp[:, 2].min() + 0.1 * np.ptp(allp[:, 2])]
        centre = np.array([*base[:, :2].mean(0), allp[:, 2].min()])        # stand on its stem
        parts = [MeshData(p.material, (p.points - centre) * s, p.tris, p.uv, p.normals) for p in parts]
        leaf = _leaf(meshes, k, centre, s)
        n_cut = sum(len(p.tris) for p in parts)
        parts = reduce(parts, k.budget)
        allp, tris = _merged(parts)
        n_reduced = len(tris)
        if len(tris) > k.budget:                            # many tiny leaves PolyReduce can't collapse
            keep = pm.drop_smallest(allp, tris, k.budget)
            ends = np.cumsum([len(p.tris) for p in parts])
            parts = [MeshData(p.material, p.points, p.tris[keep[e - len(p.tris):e]], p.uv, p.normals)
                     for p, e in zip(parts, ends)]
            allp, tris = _merged(parts)
        mats, albedo = fit_albedo(parts, mats, OUT / name)
        write_variant(name, parts, mats)
        h = float(allp[:, 2].max())
        r = float(np.hypot(allp[:, 0], allp[:, 1]).max())
        files = tuple(sorted(str(p.relative_to(OUT)) for p in (OUT / name).rglob("*") if p.is_file()))
        out.append(pm.Variant(k.name, name, f"{name}/{name}.usda", files, int(len(tris)), round(h, 3),
                              round(float(np.ptp(allp[:, :2], axis=0).max()), 3), round(leaf, 4),
                              (round(min(r, 0.5 * np.ptp(allp[:, :2], axis=0).max()), 3), round(0.8 * h, 3)), albedo,
                              pm.mesh_fill(allp, tris)))
        print(f"{name}: {out[-1].tris} tris, {h:.2f} m tall, {out[-1].spread:.2f} m wide, "
              f"leaf {out[-1].leaf * 100:.1f} cm (scale {s:.3f}; {cut_px} px: {n_cut} cut -> {n_reduced} reduced -> {out[-1].tris})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--downloads", type=Path, default=REPO.parent / "downloads")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tmp", type=Path, default=REPO / "out" / "plant_images",
                    help="where images embedded in .glb downloads are written (not shipped)")
    a = ap.parse_args(argv)
    old = list(pm.library().variants)
    built = [v for v in old if a.only and v.kind not in a.only]
    for k in pm.KINDS:
        if a.only and k.name not in a.only:
            continue
        built += build_kind(k, a.downloads, a.tmp)
    built = [v for v in built if v.kind in pm.KIND_BY_NAME]
    pm.write_library(built)
    probs = pm.library_problems(pm.Library(tuple(built)))
    print("library problems:" if probs else "library: every kind within its real bands", *probs, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
