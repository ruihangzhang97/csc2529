"""Import-path helper: importing this module puts this directory and the repo root at the front of sys.path.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Move (or insert) each path to position 0, de-duplicating; the repo root ends up first, then this directory.
for p in (str(HERE), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
