"""Score one model on the token efficiency benchmark, inside the Halo image on one GPU.

Generates items of --split for --item-seed, at the base size unless --length and --n-bins say otherwise, collects
one reasoned reply to each at every sampling seed under the largest budget of that size, and prints the report it
also writes to OUT/report.json.
Run: python -m competition.state_tracking.evaluate --split heldout --out DIR [--adapter DIR] [--item-seed N]
To score a registered item file and no other, add --expect-sha256 with its checksum.
The base model loads at the revision the training recipe pins, unless --model-revision names another or --model
is a directory.
A few minutes instead of hours: add --n-sets 1 --seeds 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from competition.role_conflict.replies import collect_replies

from .budgets import by_budget, caps_for
from .generator import DEPTHS, LENGTH, N_BINS, SPLITS, generate
from .prompt_baseline import with_draft_instruction
from .readout import load

REASONING_EFFORT = "minimal"  # the lowest named effort at which the release still writes its reasoning
ADAPTER_WEIGHTS = "adapter_model.safetensors"  # the file of a saved LoRA adapter that holds its weights
ADAPTER_CONFIG = "adapter_config.json"  # the file that holds its rank, scaling and target modules
RECIPE = Path(__file__).with_name("inkling2-mini-offline-grpo-lora.yaml")


def parse_effort(text: str) -> str | float:
    """``text`` as a reasoning effort: a number where it reads as one, else the level name it is."""
    try:
        return float(text)
    except ValueError:
        return text


def release_of_recipe() -> tuple[str, str]:
    """The base model the training recipe names and the revision it pins, which the adapter was trained on.
    Raises ValueError when the recipe no longer states both."""
    text = RECIPE.read_text()
    found = [
        re.search(rf"^{key}: *(\S+)", text, flags=re.MULTILINE) for key in ("model_name_or_path", "model_revision")
    ]
    if not all(found):
        raise ValueError(f"{RECIPE.name} does not state model_name_or_path and model_revision")
    return found[0][1], found[1][1]


def resolve_model(model: str, revision: str | None, download: Callable[[str, str], str]) -> tuple[str, str | None]:
    """Where to load the base model from, and its revision. A directory is taken as it is, with no revision. A
    Hub name is fetched once by ``download`` at ``revision``, or at the recipe's pinned revision when it is the
    recipe's model and no revision is given, so that a later commit to the Hub repository cannot change what is
    scored. Raises ValueError on a revision given with a directory and on another Hub name given without one."""
    if Path(model).is_dir():
        if revision:
            raise ValueError(f"{model} is a directory, which has no revision: leave --model-revision out")
        return model, None
    name, pinned = release_of_recipe()
    revision = revision or (pinned if model == name else None)
    if revision is None:
        raise ValueError(f"{model} is not the recipe's model {name}: give --model-revision to pin what is scored")
    return download(model, revision), revision


def fetch_snapshot(repo_id: str, revision: str) -> str:
    """The local directory of ``repo_id`` at ``revision``, downloaded from the Hub where the cache lacks it."""
    from huggingface_hub import constants, snapshot_download  # noqa: PLC0415  only in the Halo image

    # The submitted base is public. A saved login must not mask an access failure during reproduction.
    token = False if (repo_id, revision) == release_of_recipe() else None
    # With a commit SHA and no cached file listing, Hub 1.33 otherwise tries /tree even in offline mode.
    return snapshot_download(
        repo_id=repo_id, revision=revision, token=token, local_files_only=constants.HF_HUB_OFFLINE
    )


def dump(items: list[dict]) -> str:
    """``items`` as the JSON lines this command writes and checksums."""
    return "".join(json.dumps(item, sort_keys=True) + "\n" for item in items)


def build_report(items: list[dict], replies: list[dict], seeds: list[int]) -> dict:
    """What a finished run reports: ``budgets.by_budget`` over every reply, whose interval redraws whole sets with
    all their seeds, then the mean credit of each sampling seed and the mean generated tokens and seconds of an
    answered request. Raises as ``readout.grade`` does."""
    answered = [reply for reply in replies if not reply.get("error")]
    return by_budget(items, replies) | {
        "mean_credit_by_seed": {
            seed: by_budget(items, [reply for reply in replies if reply["seed"] == seed])["mean_credit"]
            for seed in seeds
        },
        "mean_completion_tokens": mean(reply["completion_tokens"] for reply in answered) if answered else None,
        "mean_seconds": mean(reply["seconds"] for reply in answered) if answered else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=[split for split in SPLITS if split != "train"], required=True)
    ap.add_argument("--out", required=True, help="a fresh directory outside the checkout for each model and run")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--model-revision", help="the Hub revision of --model; by default the one the recipe pins")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument("--item-seed", type=int, default=0, help="the generator seed")
    ap.add_argument("--n-sets", type=int, default=10, help=f"sets to generate; each makes {len(DEPTHS)} items")
    ap.add_argument("--length", type=int, default=LENGTH, help=f"operations in a list, a multiple of {LENGTH}")
    ap.add_argument("--n-bins", type=int, default=N_BINS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument(
        "--effort",
        type=parse_effort,
        default=REASONING_EFFORT,
        help="the reasoning effort of every request: a level name, or a number the release's template takes",
    )
    ap.add_argument(
        "--draft-sentence",
        action="store_true",
        help="add the prompt baseline's sentence to every system message (prompt_baseline.py)",
    )
    ap.add_argument(
        "--expect-sha256",
        help="the checksum a registered item file had: stop before any model loads if this code generates another",
    )
    ap.add_argument(
        "--expect-adapter-sha256",
        help=f"the checksum a frozen adapter's {ADAPTER_WEIGHTS} had: stop before any model loads if --adapter differs",
    )
    ap.add_argument(
        "--expect-adapter-config-sha256",
        help=f"the same for its {ADAPTER_CONFIG}, which holds the LoRA scaling and targets",
    )
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roster = generate(a.split, a.n_sets, a.item_seed, a.length, a.n_bins)
    items = with_draft_instruction(roster) if a.draft_sentence else roster
    blob = dump(items)
    # A stopped run may have only a roster or partial replies. Reserve the roster before loading either model.
    for path in (out / "replies.jsonl", out / "report.json"):
        if path.exists() or path.is_symlink():
            sys.exit(f"{path} already exists. Choose a fresh --out directory.")
    try:
        with (out / "items.jsonl").open("x") as f:
            f.write(blob)
    except FileExistsError:
        sys.exit(f"{out / 'items.jsonl'} already exists. Choose a fresh --out directory.")
    generated = {"split": a.split, "n_sets": a.n_sets, "item_seed": a.item_seed, "draft_sentence": a.draft_sentence}
    generated |= {"length": a.length, "n_bins": a.n_bins}
    # Two runs are comparable when their rosters match; the items differ when one of them adds the sentence.
    generated["roster_sha256"] = hashlib.sha256(dump(roster).encode()).hexdigest()
    generated["sha256"] = hashlib.sha256(blob.encode()).hexdigest()
    if a.expect_sha256 and generated["sha256"] != a.expect_sha256:
        sys.exit(
            f"The items generated for {generated} have sha256 {generated['sha256']}, not the registered "
            f"{a.expect_sha256}: the generator or its arguments changed since the file was registered."
        )
    for name, expected in (
        (ADAPTER_WEIGHTS, a.expect_adapter_sha256),
        (ADAPTER_CONFIG, a.expect_adapter_config_sha256),
    ):
        if not expected:
            continue
        if not a.adapter:
            sys.exit(f"A checksum was given for {name} and no --adapter was given.")
        found = hashlib.sha256((Path(a.adapter) / name).read_bytes()).hexdigest()
        generated[f"sha256 of {name}"] = found
        if found != expected:
            sys.exit(
                f"{a.adapter}/{name} has sha256 {found}, not the registered {expected}: this is not the adapter "
                "that was frozen."
            )
    from competition.role_conflict.local_model import (  # noqa: PLC0415  torch and halo exist only in the Halo image
        EFFORT_FIELD,
        build_local_responder,
    )

    try:
        model, revision = resolve_model(a.model, a.model_revision, fetch_snapshot)
    except ValueError as error:
        sys.exit(str(error))
    extra = {EFFORT_FIELD: a.effort}
    max_tokens = caps_for(roster[0])[-1]  # the largest budget, which grows with the list
    settings = {"model": a.model, "model_revision": revision, "adapter": a.adapter, "temperature": a.temperature}
    settings |= {"max_tokens": max_tokens, "extra_body": extra, "generated": generated, "seeds": a.seeds}
    respond = build_local_responder(model, a.adapter, temperature=a.temperature, max_tokens=max_tokens, extra=extra)
    collect_replies(respond, items, a.seeds, out / "replies.jsonl", concurrency=1)

    report = settings | build_report(items, load(str(out / "replies.jsonl")), a.seeds)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    sys.stdout.write("\n===== report\n")
    low, high = report["mean_credit_interval"] or (None, None)
    sys.stdout.write(f"  mean credit              {report['mean_credit']}  (interval over sets {low} to {high})\n")
    sys.stdout.write(f"  share right              {report['right']}\n")
    for cap, share in report["right_within_cap"].items():
        sys.stdout.write(f"  right within {cap:>4} tokens {share}\n")
    sys.stdout.write(f"  generated tokens, mean   {report['mean_completion_tokens']}\n")
    sys.stdout.write(
        f"  cut off, failed          {report['cut_off']}, {report['failed']} of {len(items) * len(a.seeds)}\n"
    )
    sys.stdout.write(f"  report: {out / 'report.json'}\n")


if __name__ == "__main__":
    main()
