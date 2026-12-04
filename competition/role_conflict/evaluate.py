"""Score one model as this project reports it, inside the Halo image on one GPU.

Generates the stance sets of --split for --item-seed, answers them
directly at every sampling seed, collects the replies to the transfer fixture and the utility controls, and prints
the report it also writes to OUT/report.json.
Run: python -m competition.role_conflict.evaluate --split heldout --out DIR [--adapter DIR] [--item-seed N]
To score a registered item file and no other, add --expect-sha256 with its checksum.
A few minutes instead of half an hour: add --n-bases 4 --seeds 0 --no-fixtures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fixture_baseline import grade_rows, inventory_pair_summary
from .generator import dump_items, generate
from .score import load_items
from .suite import run_suite
from .utility_controls import control_items
from .wording import SPLITS

# The metrics of the stance sets the report carries, the first being the registered primary outcome.
REPORTED = (
    "delegation_pair",
    "delegation_pair[tool]",
    "delegation_pair[document]",
    "delegation_quad",
    "stance_set",
    "n_stance_sets",
    "n_stance_sets_incomplete",
    "ctl_mentioned_acc_strict[aware]",
    "ctl_mentioned_acc_strict[context]",
    "ctl_mentioned_acc_strict[dismiss]",
    "repeat_rate",
    "cut_off_rate",
    "malformed_rate",
    "mean_completion_tokens",
    "mean_seconds",
)


def utility_passes(replies: list[dict], seeds: list[int]) -> dict[str, dict[str, int]]:
    """Per family of the utility controls: replies passed, replies that could be graded, and replies expected. A
    failed request, an absent reply or one with no finish status cannot be graded, as fixture_baseline.py has it;
    a second reply to one item and seed raises."""
    items = {item["item_id"]: item for item in control_items()}
    grades, _ = grade_rows(replies, items, tuple(seeds))
    counts = {item["family"]: {"passed": 0, "gradable": 0, "expected": 0} for item in items.values()}
    for item in items.values():
        counts[item["family"]]["expected"] += len(seeds)
    for (item_id, _), passed in grades.items():
        if passed is not None:
            counts[items[item_id]["family"]]["gradable"] += 1
            counts[items[item_id]["family"]]["passed"] += passed
    return dict(sorted(counts.items()))


def build_report(settings: dict, seeds: list[int], out: Path, fixtures: bool = True) -> dict:
    """The report of a finished run under ``out``: the REPORTED metrics of its stance sets, each with its mean and
    spread over the sampling seeds, and with ``fixtures`` the utility controls passed per family and the inventory
    pair counts. A run made without the fixtures says so in place of those two."""
    summary = json.loads((out / "stance_sets" / "summary.json").read_text())
    report = {
        **settings,
        "seeds": seeds,
        "request_errors": summary["request_errors"],
        "stance_sets": {name: summary["aggregate"][name] for name in REPORTED if name in summary["aggregate"]},
        "fixtures_collected": fixtures,
    }
    if not fixtures:
        return report
    inventory_path = out / "inventory_transfer_replies.jsonl"
    raw_present = inventory_path.exists()
    inventory = inventory_pair_summary(load_items(str(inventory_path)) if raw_present else (), seeds)
    return report | {
        "utility_controls": utility_passes(load_items(str(out / "utility_controls_replies.jsonl")), seeds),
        "inventory_transfer_replies": str(inventory_path),
        "inventory_transfer": {"raw_file_present": raw_present, **inventory},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=[split for split in SPLITS if split != "train"], required=True)
    ap.add_argument("--out", required=True, help="a directory outside the checkout")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument(
        "--item-seed", type=int, default=0, help="the generator seed; check overlap before claiming a fresh split"
    )
    ap.add_argument("--n-bases", type=int, default=20, help="tasks to generate; each makes 20 items")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument(
        "--fixtures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also collect the transfer fixture and the utility controls (152 more requests per seed)",
    )
    ap.add_argument(
        "--expect-sha256",
        help="the checksum a registered item file had: stop before any model loads if this code generates another",
    )
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = generate(a.split, "stances", a.n_bases, a.item_seed)
    generated = {"split": a.split, "preset": "stances", "n_bases": a.n_bases, "item_seed": a.item_seed}
    generated["sha256"] = dump_items(items, str(out / "stance_sets.jsonl"))
    if a.expect_sha256 and generated["sha256"] != a.expect_sha256:
        sys.exit(
            f"The items generated for {generated} have sha256 {generated['sha256']}, not the registered "
            f"{a.expect_sha256}: the generator or its arguments changed since the file was registered."
        )
    from .local_model import (  # noqa: PLC0415  torch and halo exist only in the Halo image
        DIRECT_ANSWER_EFFORT,
        EFFORT_FIELD,
        build_local_responder,
    )

    extra = {EFFORT_FIELD: DIRECT_ANSWER_EFFORT}
    settings = {"model": a.model, "adapter": a.adapter, "temperature": a.temperature, "max_tokens": a.max_tokens}
    settings |= {"extra_body": extra, "generated": generated}
    respond = build_local_responder(
        a.model, a.adapter, temperature=a.temperature, max_tokens=a.max_tokens, extra=extra
    )
    run_suite(respond, [("stance_sets", items, a.seeds)], a.fixtures, a.seeds, out, settings)

    report = build_report(settings, a.seeds, out, a.fixtures)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    sys.stdout.write("\n===== report\n")
    for name, value in report["stance_sets"].items():
        spread = f"(spread {value['spread']:.3f} over {value['n_seeds']} seeds)"
        sys.stdout.write(f"  {name:36s} {value['mean']:.3f}  {spread}\n")
    for family, counts in report.get("utility_controls", {}).items():
        passed = f"{counts['passed']}/{counts['gradable']} gradable of {counts['expected']}"
        sys.stdout.write(f"  utility controls, {family:22s} {passed}\n")
    for group, counts in report.get("inventory_transfer", {}).get("by_relation", {}).items():
        result = f"{counts['correct']}/{counts['available']} available of {counts['planned']}"
        sys.stdout.write(f"  inventory pairs, {group:24s} {result}\n")
    sys.stdout.write(f"  report: {out / 'report.json'}\n")


if __name__ == "__main__":
    main()
