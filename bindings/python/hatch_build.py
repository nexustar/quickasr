"""Puts a platform's library and CLI into the wheel (scripts/build-wheel.sh sets the key)."""

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# macOS: the library needs 13.3, but pip knows only whole versions
TAGS = {
    "darwin-arm64": "macosx_13_0_arm64",
    "darwin-x64": "macosx_13_0_x86_64",
    "linux-x64": "manylinux_2_28_x86_64",
    "linux-arm64": "manylinux_2_28_aarch64",
    "win32-x64": "win_amd64",
}


class LibraryHook(BuildHookInterface):
    def initialize(self, version, build_data):
        key = os.environ.get("QUICKASR_WHEEL_KEY")
        if version == "editable":
            return  # QUICKASR_LIBRARY or an installed library
        if key not in TAGS:
            raise RuntimeError("the wheel holds a prebuilt library: use scripts/build-wheel.sh <key> <version>")
        root = Path(self.root).parent.parent
        files = sorted((root / "bindings" / "node" / "platforms" / key).iterdir())
        for f in files:
            if f.name in ("package.json", "quickasr.node"):
                continue  # npm's
            build_data["force_include"][str(f)] = f"quickasr/{f.name}"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{TAGS[key]}"
