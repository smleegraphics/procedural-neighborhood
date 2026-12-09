"""Measure each house texture set's average colour (linear RGB, sRGB decoded), image size and its
roughness map's 2nd / 98th percentile (raw).

    ../hython-<stream>.sh scripts/assets/measure_house_textures.py          # prints JSON

house_materials.TEXTURE_SETS records the means and roughness percentiles; tests/test_house_materials.py runs this
(houdini mark: OpenImageIO ships with Houdini, not the venv) and checks they still match.
"""
import json
import sys
from pathlib import Path

import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from neighborhood.house_materials import TEXTURE_ROOT, TEXTURE_SETS  # noqa: E402

ASSETS = Path(__file__).resolve().parents[2] / "assets"

out = {}
for name, t in TEXTURE_SETS.items():
    buf = oiio.ImageBuf(str(ASSETS / TEXTURE_ROOT / name / t.color))
    if buf.has_error:
        raise SystemExit(f"{name}: {buf.geterror()}")
    linear = oiio.ImageBufAlgo.colorconvert(buf, "sRGB", "linear")
    stats = oiio.ImageBufAlgo.computePixelStats(linear)
    rough = oiio.ImageBuf(str(ASSETS / TEXTURE_ROOT / name / t.rough))
    r = sorted(float(v) for v in rough.get_pixels(oiio.FLOAT)[..., 0].ravel())
    p2, p98 = r[len(r) * 2 // 100], r[len(r) * 98 // 100]
    out[name] = {"mean": [round(x, 3) for x in stats.avg[:3]], "size": [buf.spec().width, buf.spec().height],
                 "rough_map": [round(p2, 2), round(p98, 2)]}
print(json.dumps(out, indent=1, sort_keys=True))
