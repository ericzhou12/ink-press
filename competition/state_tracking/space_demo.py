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
from .readout import is_right, load
from .space_article import FIGURES, article

HERE = Path(__file__).parent
SOURCE = HERE / "space"
RUN = HERE / "results" / "paired-dev-1"
ARMS = ("release", "adapter")
PAGE = ("index.html", "README.md")


def summary() -> dict:
    """The headline of each arm, as the audit of the run holds it."""
    pooled = json.loads((RUN / "audit.json").read_text())["pooled"]
    return {
        arm: {
            "right": pooled[arm]["right_count"],
            "tokens": pooled[arm]["mean_generated_tokens"],
            "seconds": pooled[arm]["mean_seconds"],
            "credit": pooled[arm]["mean_credit"],
        }
        for arm in ARMS
    }


def questions() -> list[dict]:
    """Every development question with both arms' replies at each sampling seed. Raises ValueError when an arm
    does not hold one reply for each question and seed, or when the right answers do not add up to the audit's."""
    items = load(str(RUN / "release" / "items.jsonl"))
    replies = {arm: {(r["item_id"], r["seed"]): r for r in load(str(RUN / arm / "replies.jsonl"))} for arm in ARMS}
    seeds = sorted({seed for _, seed in replies["release"]})
    wanted = {(item["item_id"], seed) for item in items for seed in seeds}
    if any(set(replies[arm]) != wanted for arm in ARMS):
        raise ValueError("an arm does not hold one reply for each question and seed")
    rows = []
    for item in items:
        by_seed = {}
        for seed in seeds:
            by_seed[str(seed)] = {}
            for arm in ARMS:
                reply = replies[arm][item["item_id"], seed]
                by_seed[str(seed)][arm] = {
                    "answer": reply["response"],
                    "right": bool(is_right(item, reply)),
                    "cut_off": reply["finish_reason"] == "length",
                    "tokens": reply["completion_tokens"],
                    "seconds": reply["seconds"],
                    "reasoning": reply["reasoning"] or "",
                }
        rows.append(
            {
                "label": f"Set {int(item['set_id'].rsplit('-', 1)[1]) + 1}",
                "depth": item["depth"],
                "question": item["messages"][-1]["content"],
                "expected": item["expected"],
                "replies": by_seed,
            }
        )
    headline = summary()
    for arm in ARMS:
        right = sum(reply[arm]["right"] for row in rows for reply in row["replies"].values())
        if right != headline[arm]["right"]:
            raise ValueError(f"the {arm} replies hold {right} right answers, not the audit's {headline[arm]['right']}")
    return rows


def build(out: Path, *, final: bool = False) -> None:
    """Write the page, its data and the figures the article places into the new folder ``out``. Raises ValueError
    as ``article`` does, which for a ``final`` build includes an article the authors have not finished, before
    anything is written."""
    text = article(final=final)
    data = {"cap": CAPS[-1], "summary": summary(), "questions": questions(), "article": text}
    out.mkdir(parents=True)
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    for name in PAGE:
        shutil.copyfile(SOURCE / name, out / name)
    for name in sorted({block["file"] for block in text["blocks"] if block["kind"] == "figure"}):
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
