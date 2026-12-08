"""Prepare a local copy of the GRPO dataset with unambiguous split names. Never uploads files.

python -BS -m competition.state_tracking.stage_dataset --out NEW_DIRECTORY [--writeup ADDRESS]
python -B -m competition.state_tracking.stage_dataset --check DIRECTORY --load [--writeup ADDRESS]
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .rank_direction import prepare

HERE = Path(__file__).resolve().parent
SPLITS = {"train": "ordinary.jsonl", "validation": "validation.jsonl"}
PLACEHOLDER = "WRITEUP_ADDRESS"


def contents(writeup: str | None = None) -> dict[str, bytes]:
    """Use only the original rewards and validation rows, byte-checked against POOL-ST-1 by prepare."""
    card = (HERE / "cards/dataset.md").read_text(encoding="utf-8")
    if card.count(PLACEHOLDER) != 1:
        raise ValueError(f"dataset.md should name {PLACEHOLDER} once")
    if writeup is not None:
        url = urlsplit(writeup)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or PLACEHOLDER in writeup
            or any(c.isspace() for c in writeup)
        ):
            raise ValueError("Supply a single public HTTPS writeup address")
        card = card.replace(PLACEHOLDER, writeup)
    rows, _ = prepare()
    return {"README.md": card.encode("utf-8")} | {f"{name}.jsonl": rows[source] for name, source in SPLITS.items()}


def verify(folder: Path, files: dict[str, bytes], *, load: bool = False) -> dict:
    if {p.name for p in folder.iterdir()} != files.keys():
        raise ValueError("Expected only README.md, train.jsonl and validation.jsonl")
    for name, data in files.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"Unexpected dataset file: {name}")
    if load:
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        from datasets import load_dataset  # noqa: PLC0415  optional in the Halo image

        # Use directory inference. Passing data_files by hand would hide accidental split merging.
        loaded = load_dataset(str(folder.resolve()))
        if set(loaded) != SPLITS.keys():
            raise ValueError("The dataset loader inferred different splits")
        for name in SPLITS:
            expected = [json.loads(line) for line in files[f"{name}.jsonl"].splitlines()]
            if loaded[name].to_list() != expected:
                raise ValueError(f"Loader changed the rows in {name}")
    return {
        "loaded": load,
        "rows": {name: len(files[f"{name}.jsonl"].splitlines()) for name in SPLITS},
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


def stage(folder: Path, files: dict[str, bytes]) -> None:
    if folder.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Choose a new directory outside the checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in files.items():
        with (folder / name).open("xb") as stream:
            stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--load", action="store_true", help="also check local split inference with datasets")
    parser.add_argument("--writeup", help="public article URL, identical for staging and checking")
    args = parser.parse_args()
    bundle = contents(args.writeup)
    if args.writeup is None:
        sys.stderr.write(f"Draft only. The card still holds {PLACEHOLDER}. Stage with --writeup before publishing.\n")
    if args.out:
        stage(args.out, bundle)
    sys.stdout.write(json.dumps(verify(args.out or args.check, bundle, load=args.load), indent=2) + "\n")
