"""Write a local copy of the adapter as it goes on the Hugging Face Hub: the model card, license and files that
inference loads, each checked against the submitted adapter's checksum. Never uploads.

Run: python -m competition.state_tracking.stage_adapter --source CHECKPOINT_DIR --out NEW_DIRECTORY [--writeup ADDRESS]
"""

import argparse
import shutil
import sys
from pathlib import Path

from . import rehearsal_audit
from .release_card import PLACEHOLDER, render_card
from .reward_transfer_worker import sha256

CARD = Path(__file__).with_name("cards") / "model.md"


def release_documents(writeup: str | None) -> dict[str, bytes]:
    """The two non-inference files shared by staging and final public verification."""
    return {
        "README.md": render_card(CARD, writeup).encode(),
        "LICENSE": (Path(__file__).resolve().parents[2] / "APACHE-2.0.txt").read_bytes(),
    }


def stage(source: Path, out: Path, writeup: str | None) -> dict[str, str]:
    """Copy the adapter's pinned files from the checkpoint directory ``source`` into the new directory ``out``
    with the model card and license, and return the six inference checksums. Nothing else of the checkpoint
    is copied. Raises ValueError when a pinned file is missing from ``source`` or is not the submitted adapter's,
    and FileExistsError when ``out`` exists."""
    pins = rehearsal_audit.ADAPTER | rehearsal_audit.PROCESSOR
    for name, expected in pins.items():
        path = source / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"{name} is missing from {source} or is not the submitted adapter's file")
    documents = release_documents(writeup)
    out.mkdir(parents=True)
    for name in pins:
        shutil.copyfile(source / name, out / name)
    for name, data in documents.items():
        (out / name).write_bytes(data)
    return rehearsal_audit.check_adapter(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="the checkpoint directory of the submitted adapter")
    parser.add_argument("--out", type=Path, required=True, help="a directory that does not exist yet")
    parser.add_argument("--writeup", help=f"the writeup's address, put in place of {PLACEHOLDER} on the card")
    args = parser.parse_args()
    try:
        files = stage(args.source, args.out, args.writeup)
    except ValueError as error:
        sys.exit(str(error))
    for name, digest in sorted(files.items()):
        sys.stdout.write(f"{digest}  {name}\n")
    if not args.writeup:
        sys.stdout.write(f"The card still holds {PLACEHOLDER}: stage again with --writeup before publishing.\n")


if __name__ == "__main__":
    main()
