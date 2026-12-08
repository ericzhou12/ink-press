"""First-pass redaction for an approved folder of text files. Prints counts and uploads nothing.

Zero residual matches only covers these patterns. Review filenames, images, encoded contents, private links
and unrelated personal material separately. The copy still needs independent scanning and human review.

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
    ("GitHub token", r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    # Markdown can escape the separator. JSON can then escape those backslashes again.
    ("Baseten key", r"\bb10_[A-Za-z0-9_-]{6,}\\*\.[A-Za-z0-9_-]{20,}"),
    ("Nebius key", r"\bv1\\*\.[A-Za-z0-9_-]{32,}={0,2}\\*\.[A-Za-z0-9_-]{32,}={0,2}"),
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
    if source.is_symlink() or not source.is_dir() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a real source directory and a separate destination outside it")
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Keep the draft outside this checkout")
    paths = sorted(source.rglob("*"))
    for path in paths:
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Remove links and special files from the source before copying")
        if any(pattern.search(path.name) for _, pattern in COMPILED):
            raise ValueError("A source name contains a possible secret or address. Rename it before copying.")
    out.mkdir(mode=0o700, parents=True)
    files, counts = 0, Counter()
    for path in paths:
        if path.is_dir():
            continue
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
    sys.stdout.write(f"{files} files copied\n")
    for name, _ in PATTERNS:
        sys.stdout.write(f"  {counts[name]:6d} replaced, {left[name]} left: {name}\n")
    sys.stdout.write(
        "Zero remaining matches does not establish safety. Run an independent scanner such as trufflehog and review private "
        "links, images, encoded data, filenames and personal content before considering any release.\n"
    )
    if left:
        sys.exit("Matches are left in the copy.")


if __name__ == "__main__":
    main()
