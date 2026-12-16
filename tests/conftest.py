"""Ensure project root is on sys.path and default auth mode for legacy unit tests."""

import os
import sys
from pathlib import Path

os.environ.setdefault("SCARCITYLAB_REQUIRE_AUTH", "0")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
