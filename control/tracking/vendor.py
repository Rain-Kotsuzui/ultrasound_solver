"""Load the preserved upstream tracker and its original local dependencies."""

from functools import lru_cache
import importlib
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def tracker():
    directory = str(Path(__file__).parent / "upstream")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module("hand_track")
