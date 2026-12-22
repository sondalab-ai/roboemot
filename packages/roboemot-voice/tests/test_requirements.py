"""requirements-test.txt follows pyproject.toml and never installs a voice model."""

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"kittenml", "transformers", "torch"}


def pins(lines) -> dict[str, str]:
    """Package name to version, "" without a pin."""
    found = {}
    for line in lines:
        if line := line.split("#")[0].strip():
            name, _, version = line.partition("==")
            found[re.sub(r"\[.*", "", name).strip().lower()] = version.strip()
    return found


class Requirements(unittest.TestCase):
    def setUp(self):
        self.service = pins(tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["dependencies"])
        self.tests = pins((ROOT / "requirements-test.txt").read_text("utf-8").splitlines())

    def test_every_pin_is_the_services_own(self):
        pinned = {name: version for name, version in self.tests.items() if version}
        self.assertTrue(pinned)
        self.assertEqual(pinned, {name: self.service.get(name) for name in pinned})

    def test_every_package_of_the_service_is_there_but_the_models(self):
        self.assertEqual(set(self.service) - MODELS - set(self.tests), set())
        self.assertEqual(MODELS & set(self.tests), set())


if __name__ == "__main__":
    unittest.main()
