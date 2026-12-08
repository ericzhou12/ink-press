"""Verify the reused local container and public checkpoint on the allocated node."""

import hashlib
import json
import sys
from pathlib import Path


def verify(root):
    pins = json.loads((root / "expected-assets.json").read_text())
    for name, spec in pins.items():
        path = root / "assets" / name
        if isinstance(spec, str):
            digest = spec
        else:
            if path.stat().st_size != spec["bytes"]:
                raise ValueError(f"Wrong file size for {name}")
            digest = spec["digest"]
        observed = hashlib.sha1(f"blob {spec['bytes']}\0".encode()) if len(digest) == 40 else hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                observed.update(chunk)
        if observed.hexdigest() != digest:
            raise ValueError(f"Wrong asset digest for {name}")
    sys.stdout.write(f"Verified {len(pins)} pinned assets.\n")


if __name__ == "__main__":
    verify(Path.cwd())
