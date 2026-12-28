"""TextureSet: one CC0 texture set's files, repeat size and mean colour (plain data, no pxr).

Shared by the decision modules that pick finishes (house_materials, yards) and the USD
material builder (usd_looks.author_textured). It lives here, not in usd_looks, so that a
decision module can use it without importing the USD side (usd_looks imports yards, which
imports houses: keeping TextureSet there made houses → house_materials → usd_looks a cycle).
"""
from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[float, float, float]
NORMAL_SCALE = 1.0       # a NormalGL map at the strength its maker baked (MaterialX normalmap's own default)


@dataclass(frozen=True)
class TextureSet:
    """File names inside its folder (<texture_root>/<set>/ under the repo's assets/), how many
    metres one repeat covers (along, up), and its measured mean colour (linear RGB), which a
    caller divides a target colour by to get a tint, and the albedo its brightness is calibrated to.

    author_textured remaps the roughness map linearly so rough_map → roughness (UsdUVTexture
    scale/bias); a near-constant map (span < 0.02) becomes the range's midpoint. Why: photo-scanned
    roughness maps span whatever their capture gave (Grass004's median is 0.25, real grass is
    ~0.8-1.0), which made lawns sparkle at low sun angles (Sam, Karma, Dec 5)."""
    color: str
    normal: str
    rough: str
    tile: tuple[float, float]
    mean: RGB
    roughness: tuple[float, float]   # real-world range (lo, hi) the map is remapped into
    rough_map: tuple[float, float]   # the map's measured 2nd and 98th percentile (raw .r)
    irregular: bool                  # no grid, courses or boards: may be rescaled and rotated to break the repeat
    albedo: float                    # target mean reflectance, linear luminance (Rec.709), cited where it's set
    normal_scale: float = NORMAL_SCALE   # strength of its NormalGL map (MaterialX normalmap `scale`), when normals are on

    @property
    def gain(self) -> float:
        """What the colour map is multiplied by so its mean luminance is `albedo`: brightness comes
        from the real surface, not from the photo's exposure. Hue and detail are kept."""
        return self.albedo / luminance(self.mean)


def luminance(rgb: RGB) -> float:
    """Rec.709 luminance of a linear RGB colour (what a grey-card measurement compares)."""
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
