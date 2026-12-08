"""Write a local copy of the evaluation questions as they go on the Hugging Face Hub: the card and the
development and held-out files. Never uploads.

Run: python -m competition.state_tracking.stage_eval_sets --out NEW_DIRECTORY [--writeup ADDRESS]
"""

import argparse
import hashlib
import sys
from pathlib import Path

from .evaluate import dump
from .generator import generate

CARD = Path(__file__).with_name("cards") / "eval.md"
PLACEHOLDER = "WRITEUP_ADDRESS"
N_SETS = 10
ITEM_SEED = 0
# File on the Hub -> the generator's split and the checksum the archived runs registered for its questions.
FILES = {
    "development.jsonl": ("dev", "90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf"),
    "heldout.jsonl": ("heldout", "40d9c78867e71568f1ed0cbcaa015e6deb07cb993c577c14ac1d966ff9629433"),
}


def contents(writeup: str | None = None) -> dict[str, str]:
    """The files of the repository by name. The card's writeup placeholder is filled with ``writeup`` when one is
    given. Raises ValueError when the generator no longer gives the questions the archived runs scored."""
    files = {}
    for name, (split, expected) in FILES.items():
        blob = dump(generate(split, N_SETS, ITEM_SEED))
        if hashlib.sha256(blob.encode()).hexdigest() != expected:
            raise ValueError(f"The generator's {split} questions are not the ones that were scored")
        files[name] = blob
    card = CARD.read_text()
    if card.count(PLACEHOLDER) != 1:
        raise ValueError(f"{CARD.name} should name {PLACEHOLDER} once")
    return {"README.md": card.replace(PLACEHOLDER, writeup) if writeup else card} | files


def stage(folder: Path, writeup: str | None) -> list[str]:
    """Write ``contents`` into the new directory ``folder`` and return one line a file with its checksum. Raises
    FileExistsError when the directory exists."""
    files = contents(writeup)
    folder.mkdir(parents=True)
    lines = []
    for name, text in files.items():
        (folder / name).write_text(text)
        lines.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {name}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="a directory that does not exist yet")
    parser.add_argument("--writeup", help=f"the writeup's address, put in place of {PLACEHOLDER} on the card")
    args = parser.parse_args()
    sys.stdout.write("\n".join(stage(args.out, args.writeup)) + "\n")
    if not args.writeup:
        sys.stdout.write(f"The card still holds {PLACEHOLDER}: stage again with --writeup before publishing.\n")


if __name__ == "__main__":
    main()
