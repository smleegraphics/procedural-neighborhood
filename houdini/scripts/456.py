"""Runs each time Houdini opens a scene (found on the package's houdini/ path).

Houdini loads a locked HDA's insides only when it first cooks, so diving into one before
then (e.g. usd_export in a freshly opened demo scene) shows "Contents Not Loaded". Load
the insides of our own HDAs (namespace nbhd) up front, so every network can be browsed
as soon as the scene is open.

Also set the playbar to the agents' loop: frames 0 to loop_seconds x 60 (the hip runs at 60 fps), the
range export writes as the stage's start and end time codes (agents_usd.time_range).
"""
import hou

for node in hou.node("/").allSubChildren():
    if node.type().nameComponents()[1] == "nbhd":
        node.allSubChildren(sync_delayed_definition=True)

# The playbar covers the loop the cars and people repeat (Houdini frame = USD time code).
from neighborhood.agents_usd import time_range
from neighborhood.params import LayoutParams

for node in hou.node("/").allSubChildren():
    if node.type().nameComponents()[2] == "cars_people" and node.parm("loop_seconds"):
        start, end = time_range(LayoutParams(loop_seconds=node.evalParm("loop_seconds")))
        hou.playbar.setFrameRange(start, end)
        hou.playbar.setPlaybackRange(start, end)
        break
