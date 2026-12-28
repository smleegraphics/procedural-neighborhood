"""Build assets/props/ (the real yard props) from the downloads and the procedural kit.

    ../hython-props-models.sh scripts/build/build_props.py [--downloads ../downloads] [--only ph_round_table ...]

Re-runnable: each run rewrites the models it builds and the manifest (rows for models not
rebuilt are kept). hython only for PIL; no Houdini nodes. The downloads are untrusted data: only
parsed (glTF through neighborhood.gltf_mesh, images through PIL), never run. What a model is,
how it is fitted and checked lives in neighborhood.prop_models (tested Python).

Sources: <downloads>/polyhaven-props/<id>/<id>_1k.gltf, <downloads>/sketchfab-props/<uid8>/scene.gltf
(or scene.glb: its embedded images are written to <uid8>/images/ beside it, then resized into
assets/props like any texture), and the kit textures in <downloads>/polyhaven-props/<texture id>/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from neighborhood import gltf_mesh, prop_kit
from neighborhood import prop_models as pm
from neighborhood.prop_usd import MatSpec, MeshData, write_model

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / pm.LIBRARY_DIR
MAX_TEX = 1024


def _texture(src: str, dest_dir: Path, *, neutral: bool = False, uv_meshes=None) -> str:
    """Copy one texture to dest_dir at most MAX_TEX square (neutralised to grey if asked, its mean
    taken over the texels `uv_meshes` use); returns its path relative to OUT."""
    src_p = Path(src)
    dest_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(src_p)
    img.load()
    if max(img.size) > MAX_TEX:
        f = MAX_TEX / max(img.size)
        img = img.resize((max(1, round(img.size[0] * f)), max(1, round(img.size[1] * f))), Image.LANCZOS)
    name = src_p.stem + (".png" if img.mode in ("RGBA", "LA") else ".jpg")
    if neutral:
        name = src_p.stem + "_neutral" + (".png" if img.mode in ("RGBA", "LA") else ".jpg")
        a = np.asarray(img.convert("RGBA" if img.mode in ("RGBA", "LA") else "RGB"), dtype=np.float64) / 255.0
        mask = _uv_mask(uv_meshes, img.size) if uv_meshes else None    # at the size kept, after any resize
        grey = pm.neutralise(a[..., :3], mask)
        out = np.concatenate([grey, a[..., 3:]], axis=2) if a.shape[2] == 4 else grey
        img = Image.fromarray(np.round(out * 255).astype(np.uint8))
    dest = dest_dir / name
    if dest.suffix == ".jpg":
        img.convert("RGB").save(dest, quality=90)
    else:
        img.save(dest)
    return dest.relative_to(OUT).as_posix()


def _uv_mask(meshes, size) -> np.ndarray:
    """Texels the model's UVs touch (vertex samples, dilated a little): the neutralise mean ignores the rest."""
    w, h = size
    m = np.zeros((h, w), bool)
    for mesh in meshes:
        if mesh.uv is None:
            continue
        uv = np.mod(mesh.uv, 1.0)
        x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
        y = np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1)
        m[y, x] = True
    return m if m.sum() > 64 else np.ones((h, w), bool)


def _part(meshes, pts, part):
    """Keep only `part`'s triangles of each mesh, points re-indexed."""
    out_m, out_p = [], []
    for m, p in zip(meshes, pts):
        keep = pm.part_mask(p, m.tris, part)
        if not keep.any():
            continue
        tris = m.tris[keep]
        used, inv = np.unique(tris, return_inverse=True)
        out_m.append(gltf_mesh.Mesh(m.material, m.points[used], None if m.uv is None else m.uv[used],
                                    None if m.normals is None else m.normals[used], inv.reshape(-1, 3), m.nodes))
        out_p.append(p[used])
    if not out_m:
        raise RuntimeError(f"part {part!r} is empty")
    return out_m, out_p


def build_gltf(src: pm.Source, path: Path) -> pm.Model:
    meshes = gltf_mesh.read(path, include=src.include, image_dir=path.parent / "images")
    if not meshes:
        raise RuntimeError(f"{src.name}: no meshes in {path}")
    m3 = pm.frame_transform(src.yaw, src.unit)
    rot = m3 / src.unit
    pts = [m.points @ m3.T for m in meshes]
    off = pm.centre(pts)                     # the whole download centred: a part keeps its place on the axis
    if src.part:
        meshes, pts = _part(meshes, [p + off for p in pts], src.part)
        off = pm.centre(pts)
    tex_dir = OUT / pm.TEXTURES / src.name
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    data, mats, textures = [], {}, []
    for m, p in zip(meshes, pts):
        mat = m.material
        key = mat.name
        uv = None if m.uv is None else np.column_stack([m.uv[:, 0], 1.0 - m.uv[:, 1]])
        nrm = None if m.normals is None else m.normals @ rot.T
        data.append(MeshData(key, p + off, m.tris, uv, nrm))
        if key in mats:
            continue
        finish = src.finishes(key)
        spec = dict(color=tuple(mat.base_color[:3]), roughness=mat.roughness, metallic=mat.metallic, finish=finish)
        if mat.color_texture:
            rel = _texture(mat.color_texture, tex_dir, neutral=finish,
                           uv_meshes=[q for q in meshes if q.material.name == key])
            textures.append(rel)
            spec["color_tex"] = f"../{rel}"
            if mat.alpha_mode == "MASK":
                spec["cutout"] = mat.alpha_cutoff
        if mat.normal_texture:
            rel = _texture(mat.normal_texture, tex_dir)
            textures.append(rel)
            spec["normal_tex"] = f"../{rel}"
        if mat.mr_texture:
            rel = _texture(mat.mr_texture, tex_dir)
            textures.append(rel)
            spec["rough_tex"] = f"../{rel}"
            spec["metal_tex"] = True
        mats[key] = MatSpec(**spec)
    return write_model(OUT / src.name, src.name, data, mats, src.kinds, src.fit, tuple(textures))


def build_kit(src: pm.Source, downloads: Path) -> pm.Model:
    parts = prop_kit.BUILDERS[src.ref]()
    tex_dir = OUT / pm.TEXTURES / src.name
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    data, mats, textures = [], {}, []
    for name, part in parts.items():
        km = prop_kit.KIT_MATERIALS[name]
        data.append(MeshData(name, part.points, part.tris, part.uv))
        spec = dict(color=km.color, roughness=km.roughness, metallic=km.metallic, finish=km.finish, glow=km.glow)
        if km.texture:
            c, n, r = (downloads / "polyhaven-props" / km.texture / f for f in prop_kit.KIT_TEXTURES[km.texture])
            spec["color_tex"] = "../" + _texture(str(c), tex_dir, neutral=km.finish)
            spec["normal_tex"] = "../" + _texture(str(n), tex_dir)
            spec["rough_tex"] = "../" + _texture(str(r), tex_dir)
            spec["rough_channel"] = "r"
            textures += [s[3:] for s in (spec["color_tex"], spec["normal_tex"], spec["rough_tex"])]
        mats[name] = MatSpec(**spec)
    return write_model(OUT / src.name, src.name, data, mats, src.kinds, src.fit, tuple(textures))


def source_file(src: pm.Source, downloads: Path) -> Path:
    if src.origin == "polyhaven":
        return downloads / "polyhaven-props" / src.ref / f"{src.ref}_1k.gltf"
    if src.origin == "sketchfab":
        folder = downloads / "sketchfab-props" / src.ref[:8]
        return folder / "scene.gltf" if (folder / "scene.gltf").is_file() else folder / "scene.glb"
    raise ValueError(src.origin)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--downloads", type=Path, default=REPO.parent / "downloads")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    old = {m.name: m for m in pm._load(str(pm.library_path()), 0)} if pm.library_path().is_file() else {}
    built = dict(old)
    for src in pm.SOURCES:
        if a.only and src.name not in a.only:
            continue
        if src.origin == "kit":
            m = build_kit(src, a.downloads)
        else:
            f = source_file(src, a.downloads)
            if not f.is_file():
                print(f"skip {src.name}: {f} not found")
                continue
            m = build_gltf(src, f)
        built[m.name] = m
        print(f"{m.name}: {m.tris} tris, size {tuple(round(s, 3) for s in m.size)}")
    built = {k: v for k, v in built.items() if k in pm.SOURCE}   # rows of removed sources go
    pm.write_library(list(built.values()))
    probs = pm.fit_problems(tuple(built.values()))
    print("fit problems:" if probs else "fit: all within tolerance", *probs, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
