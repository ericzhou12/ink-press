"""Build the files of the project's Hugging Face Space: a static page with the authors' article, the figures it
places, and a replay of the recorded development replies of the release and of the adapter side by side.

Run: python -m competition.state_tracking.space_demo OUT [--final]   (OUT must not exist)
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from .budgets import CAPS
from .paired_replies import questions
from .space_article import FIGURES, article

HERE = Path(__file__).parent
SOURCE = HERE / "space"
PAGE = ("index.html", "README.md")


def build(out: Path, *, final: bool = False) -> None:
    """Write the page, its data and the figures the article places into the new folder ``out``. Raises ValueError
    as ``article`` does, which for a ``final`` build includes an article the authors have not finished, before
    anything is written."""
    text = article(final=final)
    data = {"cap": CAPS[-1], "questions": questions(), "article": text}
    out.mkdir(parents=True)
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    for name in PAGE:
        shutil.copyfile(SOURCE / name, out / name)
    images = (block["file"] for block in text["blocks"] if block["kind"] == "figure" and not block["chart"])
    for name in sorted(set(images)):
        shutil.copyfile(FIGURES / name, out / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--final", action="store_true", help="refuse an article the authors have not finished")
    args = parser.parse_args()
    out = args.out
    build(out, final=args.final)
    sys.stdout.write("".join(f"{path.stat().st_size:>9} {path.name}\n" for path in sorted(out.iterdir())))


if __name__ == "__main__":
    main()
