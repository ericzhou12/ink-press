"""Prepare or recheck the three local Hub folders together. No upload or model calls.

python -BS -m competition.state_tracking.stage_release --source CHECKPOINT --out NEW_ROOT --writeup URL
python -B -m competition.state_tracking.stage_release --check ROOT --writeup URL --load
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rehearsal_audit, stage_adapter, stage_dataset, stage_eval_sets, verify_eval_bundle
from .release_card import render_card
from .reward_transfer_worker import sha256

REPO = Path(__file__).resolve().parents[2]
FOLDERS = ("adapter", "training", "evaluation")


def verify(root: Path, writeup: str, *, load: bool = False) -> dict:
    """Compare the local tree to the recipe, expected cards, license, and split contents."""
    if not writeup:
        raise ValueError("Supply the same HTTPS article address for all three cards")
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(FOLDERS):
        raise ValueError("The release root should contain only adapter, training and evaluation")
    for name in FOLDERS:
        folder = root / name
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
        ):
            raise ValueError(f"Expected regular files in {name} and no symlinks")

    adapter = root / "adapter"
    pins = rehearsal_audit.check_adapter(adapter)
    if {p.name for p in adapter.iterdir()} != pins.keys() | {"README.md", "LICENSE"}:
        raise ValueError("Expected exactly the six inference files, README.md and LICENSE")
    if (adapter / "README.md").read_bytes() != render_card(stage_adapter.CARD, writeup).encode():
        raise ValueError("The model card or its article address differs")
    if (adapter / "LICENSE").read_bytes() != (REPO / "APACHE-2.0.txt").read_bytes():
        raise ValueError("The adapter license differs from the staged Apache license")

    train = stage_dataset.verify(root / "training", stage_dataset.contents(writeup), load=load)
    evaluation = verify_eval_bundle.verify(root / "evaluation", writeup, load=load)
    return {
        "loaded_with_datasets": load,
        "training_rows": train["rows"],
        "evaluation_rows": {name: split["verified_messages"] for name, split in evaluation["splits"].items()},
        "sha256": {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.glob("*/*"))},
    }


def stage(source: Path, out: Path, writeup: str, *, load: bool = False) -> dict:
    """Build privately outside the checkout. Expose the three directories only after all checks pass."""
    if out.resolve().is_relative_to(REPO) or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a fresh destination outside both the checkout and the checkpoint")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        stage_adapter.stage(source, root / "adapter", writeup)
        shutil.copyfile(REPO / "APACHE-2.0.txt", root / "adapter/LICENSE")
        stage_dataset.stage(root / "training", stage_dataset.contents(writeup))
        stage_eval_sets.stage(root / "evaluation", writeup)
        report = verify(root, writeup, load=load)
        out.mkdir(mode=0o700)
        for name in FOLDERS:
            (root / name).rename(out / name)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new parent directory for the three upload folders")
    mode.add_argument("--check", type=Path, help="recheck the prepared directory without writing to it")
    parser.add_argument("--source", type=Path, help="checkpoint folder, only for --out")
    parser.add_argument("--writeup", required=True, help="public article URL for all three cards")
    parser.add_argument("--load", action="store_true", help="also check all four splits with the datasets package")
    args = parser.parse_args()
    if (args.out is None) != (args.source is None):
        parser.error("use --source together with --out, or --check on its own")
    if args.out:
        report = stage(args.source, args.out, args.writeup, load=args.load)
    else:
        report = verify(args.check, args.writeup, load=args.load)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
