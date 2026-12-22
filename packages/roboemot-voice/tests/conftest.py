"""Lets pytest run these tests from any folder. `python -m unittest discover tests` does not read this file."""

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
# The service first: its roboemot.py must win over an installed package of the same name.
sys.path[:0] = [str(TESTS.parent), str(TESTS)]
