"""Read a glTF 2.0 file (.gltf + .bin, or .glb) into triangle meshes, one per material.

Only what the prop build needs: triangles (mode 4) with POSITION, optional TEXCOORD_0 and
NORMAL, node transforms (matrix or TRS), each material's base colour, its textures and
alpha mode, and KHR_texture_transform offset and scale (applied to the UVs: the build has one UV set). Pure numpy, no Houdini: the downloads are untrusted data, so they are only parsed,
never executed. glTF is Y up, metres, +Z forward; `to_zup` turns points to our Z up frame.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Material:
    name: str
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    color_texture: str | None = None       # file path, absolute
    normal_texture: str | None = None
    mr_texture: str | None = None          # metallic (B) / roughness (G)
    metallic: float = 1.0
    roughness: float = 1.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    uv_transform: tuple[tuple[float, float], tuple[float, float], float] | None = None   # offset, scale, rotation
    uv_sets: tuple[int, ...] = ()          # TEXCOORD_n its textures name besides 0 (read() checks they equal 0)


@dataclass
class Mesh:
    """Triangles of one material, in the file's frame after node transforms (Y up)."""
    material: Material
    points: np.ndarray                     # (n, 3) float64
    uv: np.ndarray | None                  # (n, 2), glTF v (top-down), or None
    normals: np.ndarray | None             # (n, 3)
    tris: np.ndarray                       # (m, 3) int
    nodes: list[str] = field(default_factory=list)   # names of the nodes the triangles came from


def _trs(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", (0, 0, 0)), dtype=np.float64)
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    s = np.array(node.get("scale", (1, 1, 1)), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def _load(path: Path) -> tuple[dict, list[bytes]]:
    data = path.read_bytes()
    if data[:4] == b"glTF":
        _, _, total = struct.unpack_from("<4sII", data, 0)
        off, doc, bins = 12, None, []
        while off < total:
            n, kind = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + n]
            if kind == 0x4E4F534A:
                doc = json.loads(chunk)
            elif kind == 0x004E4942:
                bins.append(chunk)
            off += 8 + n
        buffers = [bins[0] if "uri" not in b else (path.parent / b["uri"]).read_bytes() for b in doc.get("buffers", [])]
        return doc, buffers
    doc = json.loads(data)
    return doc, [(path.parent / b["uri"]).read_bytes() for b in doc.get("buffers", [])]


def _accessor(doc: dict, buffers: list[bytes], i: int) -> np.ndarray:
    a = doc["accessors"][i]
    dt = np.dtype(_COMPONENTS[a["componentType"]])
    w = _WIDTH[a["type"]]
    if "bufferView" not in a:
        return np.zeros((a["count"], w), dtype=dt)
    v = doc["bufferViews"][a["bufferView"]]
    buf = buffers[v["buffer"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride") or dt.itemsize * w
    if stride == dt.itemsize * w:
        out = np.frombuffer(buf, dtype=dt, count=a["count"] * w, offset=start).reshape(a["count"], w)
    else:
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(buf, dtype=np.uint8, offset=start),
                                               shape=(a["count"], dt.itemsize * w), strides=(stride, 1))
        out = np.ascontiguousarray(rows).view(dt).reshape(a["count"], w)
    if a.get("normalized"):
        out = out.astype(np.float64) / np.iinfo(dt).max
    return out


# Embedded image types written out, and their extension. The file name and extension come only from
# the source stem, the image index and this table: never from names inside the (untrusted) file.
_IMAGE_EXT = {"image/png": "png", "image/jpeg": "jpg"}


@dataclass
class _Images:
    """Where a document's images are: beside the .gltf (uri), or embedded in a buffer view
    (.glb), then written to `out_dir` on first use as <stem>_img<i>.<ext>."""
    doc: dict
    buffers: list[bytes]
    base: Path
    stem: str
    out_dir: Path | None

    def path(self, i: int) -> str:
        img = self.doc["images"][i]
        if "uri" in img:
            return str((self.base / img["uri"]).resolve())
        if self.out_dir is None:
            raise ValueError("embedded (bufferView) image: pass read(..., image_dir=) to write it out")
        ext = _IMAGE_EXT.get(img.get("mimeType", ""))
        if ext is None:
            raise ValueError(f"embedded image {i}: unsupported mimeType {img.get('mimeType')!r}")
        dest = self.out_dir / f"{self.stem}_img{i}.{ext}"
        if not dest.exists():
            bv = self.doc["bufferViews"][img["bufferView"]]
            off = bv.get("byteOffset", 0)
            data = self.buffers[bv["buffer"]][off: off + bv["byteLength"]]
            from io import BytesIO

            from PIL import Image
            with Image.open(BytesIO(data)) as im:        # it must really be the image it claims
                if im.format != {"png": "PNG", "jpg": "JPEG"}[ext]:
                    raise ValueError(f"embedded image {i}: {im.format} data labelled {img['mimeType']}")
                im.verify()
            self.out_dir.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return str(dest.resolve())


def _image(images: _Images, tex: dict | None) -> str | None:
    if not tex:
        return None
    return images.path(images.doc["textures"][tex["index"]]["source"])


def _uv_transform(m: dict, pbr: dict, name: str):
    """The material's KHR_texture_transform (offset, scale, rotation), or None. Every texture
    reads through one UV set here, so its textures must agree on the transform."""
    found = set()
    for tex in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), m.get("normalTexture")):
        if not tex:
            continue
        t = tex.get("extensions", {}).get("KHR_texture_transform")
        if t is not None and t.get("rotation", 0.0):
            raise ValueError(f"material {name!r}: a rotated texture transform is not supported")
        found.add(None if t is None else (tuple(t.get("offset", (0.0, 0.0))), tuple(t.get("scale", (1.0, 1.0))),
                                          float(t.get("rotation", 0.0))))
    if len(found) > 1:
        raise ValueError(f"material {name!r}: its textures have different texture transforms")
    t = next(iter(found), None)
    return None if t == ((0.0, 0.0), (1.0, 1.0), 0.0) else t


def _uv_sets(m: dict, pbr: dict) -> tuple[int, ...]:
    """The UV sets (TEXCOORD_n, n > 0) the material's textures read, a transform's texCoord
    overriding its texture's."""
    out = set()
    for tex in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), m.get("normalTexture")):
        if tex:
            t = tex.get("extensions", {}).get("KHR_texture_transform", {})
            out.add(int(t.get("texCoord", tex.get("texCoord", 0))))
    return tuple(sorted(out - {0}))


def apply_uv_transform(uv: np.ndarray, t) -> np.ndarray:
    """KHR_texture_transform on glTF UVs: scaled, then offset. A rotation is refused (_uv_transform):
    no download uses one, so its sign convention is untested."""
    if t is None:
        return uv
    (ox, oy), (sx, sy), _ = t
    return np.stack([uv[:, 0] * sx + ox, uv[:, 1] * sy + oy], axis=1)


def _materials(doc: dict, images: _Images) -> list[Material]:
    out = []
    for i, m in enumerate(doc.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        name = m.get("name") or f"material_{i}"
        sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
        if sg is not None and "baseColorFactor" not in pbr and "baseColorTexture" not in pbr:
            # Spec-gloss (older Sketchfab exports): diffuse is the base colour, roughness = 1 -
            # glossiness, nothing metallic. Its specular-glossiness texture isn't read.
            pbr = {"baseColorFactor": sg.get("diffuseFactor", (1.0, 1.0, 1.0, 1.0)),
                   "baseColorTexture": sg.get("diffuseTexture"),
                   "metallicFactor": 0.0, "roughnessFactor": 1.0 - float(sg.get("glossinessFactor", 1.0))}
        out.append(Material(
            name=name,
            base_color=tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))),
            color_texture=_image(images, pbr.get("baseColorTexture")),
            normal_texture=_image(images, m.get("normalTexture")),
            mr_texture=_image(images, pbr.get("metallicRoughnessTexture")),
            metallic=float(pbr.get("metallicFactor", 1.0)),
            roughness=float(pbr.get("roughnessFactor", 1.0)),
            alpha_mode=m.get("alphaMode", "OPAQUE"),
            alpha_cutoff=float(m.get("alphaCutoff", 0.5)),
            double_sided=bool(m.get("doubleSided", False)),
            uv_transform=_uv_transform(m, pbr, name),
            uv_sets=_uv_sets(m, pbr)))
    return out


def read(path: str | Path, include=None, image_dir: str | Path | None = None) -> list[Mesh]:
    """Every triangle primitive of the default scene, world transforms applied, merged per
    material in first-seen order (scene graph order, so the result is deterministic).
    `include(node_name) -> bool` keeps only the mesh nodes it accepts (children are still visited).
    Images embedded in a .glb are written to `image_dir` (required if there are any)."""
    path = Path(path)
    doc, buffers = _load(path)
    images = _Images(doc, buffers, path.parent, path.stem, None if image_dir is None else Path(image_dir))
    mats = _materials(doc, images) or [Material("default")]
    parts: dict[int, list] = {}
    order: list[int] = []

    def visit(n: int, parent: np.ndarray) -> None:
        node = doc["nodes"][n]
        m = parent @ _trs(node)
        if "mesh" in node and (include is None or include(node.get("name", f"node_{n}"))):
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                at = prim["attributes"]
                p = _accessor(doc, buffers, at["POSITION"]).astype(np.float64)
                p = p @ m[:3, :3].T + m[:3, 3]
                uv = _accessor(doc, buffers, at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else None
                k = prim.get("material", 0) if doc.get("materials") else 0
                for n_set in mats[k].uv_sets:
                    # One UV set here: a texture on another set reads TEXCOORD_0, so that set must be a copy of it.
                    other = at.get(f"TEXCOORD_{n_set}")
                    if uv is None or other is None or not np.array_equal(_accessor(doc, buffers, other), uv):
                        raise ValueError(f"material {mats[k].name!r}: a texture reads TEXCOORD_{n_set}, "
                                         "which differs from TEXCOORD_0 (only one UV set is supported)")
                if uv is not None:
                    uv = apply_uv_transform(uv, mats[k].uv_transform)
                nrm = None
                if "NORMAL" in at:
                    nrm = _accessor(doc, buffers, at["NORMAL"]).astype(np.float64) @ np.linalg.inv(m[:3, :3])
                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                idx = (_accessor(doc, buffers, prim["indices"]).reshape(-1).astype(np.int64)
                       if "indices" in prim else np.arange(len(p)))
                tris = idx.reshape(-1, 3)
                if np.linalg.det(m[:3, :3]) < 0:           # a mirroring node flips the winding
                    tris = tris[:, ::-1]
                if k not in parts:
                    parts[k] = []
                    order.append(k)
                parts[k].append((p, uv, nrm, tris, node.get("name", f"node_{n}")))
        for c in node.get("children", []):
            visit(c, m)

    scene = doc["scenes"][doc.get("scene", 0)] if doc.get("scenes") else {"nodes": range(len(doc["nodes"]))}
    for n in scene["nodes"]:
        visit(n, np.eye(4))
    out = []
    for k in order:
        rows = parts[k]
        offs = np.cumsum([0] + [len(r[0]) for r in rows])
        has_uv = all(r[1] is not None for r in rows)
        has_n = all(r[2] is not None for r in rows)
        out.append(Mesh(mats[k],
                        np.concatenate([r[0] for r in rows]),
                        np.concatenate([r[1] for r in rows]) if has_uv else None,
                        np.concatenate([r[2] for r in rows]) if has_n else None,
                        np.concatenate([r[3] + o for r, o in zip(rows, offs)]),
                        sorted({r[4] for r in rows})))
    return out


def to_zup(p: np.ndarray) -> np.ndarray:
    """glTF Y up → Z up, keeping handedness: (x, y, z) → (x, -z, y). glTF's +Z forward becomes -Y."""
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)
