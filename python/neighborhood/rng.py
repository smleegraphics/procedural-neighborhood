"""Seeds: one master seed, an independent random stream per named system.

Changing how many random numbers one system draws never shifts another system's
stream, so e.g. new lot settings don't reshuffle the streets.
"""
from __future__ import annotations

import hashlib
import random


def sub_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def stream(seed: int, name: str) -> random.Random:
    """Python's Mersenne Twister: same output on every platform and Python 3 version."""
    return random.Random(sub_seed(seed, name))
