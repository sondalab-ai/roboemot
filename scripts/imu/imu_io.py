"""Shared by the scripts in this folder: open a recording, find the RoboEmot sources.

A recording is JSON lines, one sample per line, plain (.jsonl) or gzip-compressed (.jsonl.gz).
"""

import gzip
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO

REPO_ROOT = Path(__file__).resolve().parents[2]


def opener(path: str) -> Callable[..., IO]:
    """Return the open function for path: gzip.open for a .gz name, the built-in open otherwise.

    Pass a text mode ("rt", "at"): gzip.open defaults to binary.
    """
    return gzip.open if path.endswith(".gz") else open


def read_rows(path: str) -> Iterator[dict]:
    """Yield the samples of a .jsonl or .jsonl.gz recording."""
    with opener(path)(path, "rt") as lines:
        for line in lines:
            yield json.loads(line)


def add_repo_paths() -> None:
    """Make this checkout's roboemot packages importable, before any installed ones."""
    packages = REPO_ROOT / "packages"
    sys.path[:0] = [str(packages / n / "src") for n in ("roboemot-core", "roboemot-reachymini")]
