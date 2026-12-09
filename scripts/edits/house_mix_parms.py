"""House mix HDA edit (re-runnable): the style mix, house tone and flag-lot share settings.

    hython scripts/edits/house_mix_parms.py      (with this checkout's package: tests/houdini_run.py)

Adds LayoutParams fields to their HDAs' interfaces (same names, so sops.params_from_node picks
them up; label, default, range and help come from params.py, so the two can't drift):
- nbhd::house_placement: style_weight_<style> ×4, after drive_width;
- nbhd::houses: house_tone, after storey_height;
- nbhd::lots: flag_lot_share, after min_lot_area.
Parameters only: no node inside an HDA is added or moved. Idempotent: an existing parameter is
replaced in place with the current definition. Saves the HDAs in this checkout.
"""
import dataclasses

import hou

from neighborhood.params import LayoutParams

# HDA -> (insert after, [fields])
WANT = {
    "nbhd::house_placement": ("drive_width", ["style_weight_stone_colonial", "style_weight_tudor_revival",
                                              "style_weight_clapboard_colonial", "style_weight_stone_ranch"]),
    "nbhd::houses": ("storey_height", ["house_tone"]),
    "nbhd::lots": ("min_lot_area", ["flag_lot_share"]),
}
LABELS = {"style_weight_stone_colonial": "Mix: Stone Colonials", "style_weight_tudor_revival": "Mix: Tudor Revivals",
          "style_weight_clapboard_colonial": "Mix: Clapboard Colonials", "style_weight_stone_ranch": "Mix: Stone Ranches",
          "house_tone": "House Tone (dark ↔ light)", "flag_lot_share": "Flag Lot Share"}


def template(f: dataclasses.Field) -> hou.ParmTemplate:
    m = f.metadata
    t = hou.FloatParmTemplate(f.name, LABELS[f.name], 1, default_value=(f.default,), min=m["min"], max=m["max"],
                              min_is_strict=True, max_is_strict=True)
    t.setHelp(m["desc"])
    return t


def main() -> None:
    fields = {f.name: f for f in dataclasses.fields(LayoutParams)}
    for hda, (after, names) in WANT.items():
        n = hou.node("/obj").createNode("geo").createNode(hda)
        d = n.type().definition()
        g = d.parmTemplateGroup()
        if g.find(after) is None:
            raise SystemExit(f"{hda}: no parameter {after!r} to insert after")
        for name in names:
            t = template(fields[name])
            if g.find(name) is not None:
                g.replace(name, t)
            else:
                g.insertAfter(after, t)
            after = name
        d.setParmTemplateGroup(g)
        n2 = hou.node("/obj").createNode("geo").createNode(hda)
        print(hda, {name: n2.parm(name).eval() for name in names}, "saved", d.libraryFilePath())


main()
