"""Copy agent session files with keys, tokens and personal addresses replaced, for the trajectories a submission
attaches. Prints counts and never a matched value. Uploads nothing.

Run: python -m competition.state_tracking.redact_sessions --source DIR --out NEW_DIRECTORY
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

# What is replaced, by name: the shapes of the keys this project used, of other common ones, and of addresses
# that identify a person. A replacement keeps the name, so a reader sees what stood there.
PATTERNS = (
    ("private key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    ("Hugging Face token", r"\bhf_[A-Za-z0-9]{30,}"),
    ("White Circle key", r"\bwc(?:eu)?-[0-9a-f]{32}\b"),
    ("OpenRouter key", r"\bsk-or-v1-[A-Za-z0-9]{20,}"),
    ("API key", r"\bsk-(?!or-)[A-Za-z0-9_-]{30,}"),
    ("GitHub token", r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    ("AWS key id", r"\bAKIA[0-9A-Z]{16}\b"),
    ("Modal token", r"\ba[ks]-[A-Za-z0-9]{20,}\b"),
    ("event join link", r"\bluma\.com/join/[A-Za-z0-9_-]+"),
    ("email address", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
)
COMPILED = tuple((name, re.compile(pattern)) for name, pattern in PATTERNS)


def redact(text: str) -> tuple[str, Counter]:
    """``text`` with every match of PATTERNS replaced by its name in square brackets, and how many of each."""
    counts = Counter()
    for name, pattern in COMPILED:
        text, found = pattern.subn(f"[redacted {name}]", text)
        if found:
            counts[name] += found
    return text, counts


def copy_redacted(source: Path, out: Path) -> tuple[int, Counter]:
    """Copy every file under ``source`` into the new directory ``out`` with ``redact`` applied, and return the
    number of files and the counts. Raises FileExistsError when ``out`` exists and ValueError on a file that is
    not UTF-8 text, which this tool cannot check."""
    out.mkdir(parents=True)
    files, counts = 0, Counter()
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"{path.relative_to(source)} is not UTF-8 text: leave it out or check it by hand"
            ) from error
        clean, found = redact(text)
        target = out / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(clean, encoding="utf-8")
        files += 1
        counts += found
    return files, counts


def residue(folder: Path) -> Counter:
    """How many matches of each pattern the files under ``folder`` still hold. Empty after ``copy_redacted``."""
    counts = Counter()
    for path in (p for p in folder.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8")
        for name, pattern in COMPILED:
            found = len(pattern.findall(text))
            if found:
                counts[name] += found
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="the directory of session files")
    parser.add_argument("--out", type=Path, required=True, help="a directory that does not exist yet")
    args = parser.parse_args()
    files, counts = copy_redacted(args.source, args.out)
    left = residue(args.out)
    sys.stdout.write(f"{files} files copied to {args.out}\n")
    for name, _ in PATTERNS:
        sys.stdout.write(f"  {counts[name]:6d} replaced, {left[name]} left: {name}\n")
    sys.stdout.write(
        "These patterns do not find everything. Run a scanner such as trufflehog on the copy, and read it for "
        "personal content, before it is attached.\n"
    )
    if left:
        sys.exit("Matches are left in the copy.")


if __name__ == "__main__":
    main()
