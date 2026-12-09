"""Houdini glue: runs the plan logic inside HDAs and writes it out as SOP geometry.

This package imports `hou`; the core `neighborhood` package never does. Each HDA's
Python SOP is a one-line call into `sops`, so the code lives in git, not in nodes.
"""
