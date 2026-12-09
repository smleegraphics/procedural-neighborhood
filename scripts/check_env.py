"""Print the versions that must match between Houdini and the test environment.

Run with hython and with .venv/bin/python; the two outputs should be identical.
"""
import sys

import numpy
import shapely

import neighborhood

print(f"python {sys.version_info.major}.{sys.version_info.minor} | numpy {numpy.__version__} | "
      f"shapely {shapely.__version__} (GEOS {shapely.geos_version_string}) | neighborhood {neighborhood.__version__}")
