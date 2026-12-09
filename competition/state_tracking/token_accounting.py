"""Reconstruct the archived reward lengths and distinguish less writing from denser encoding.

python -m competition.state_tracking.token_accounting LOCAL_PINNED_INKLING_DIRECTORY
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from .paired_readout import index_rows, verify_files
from .pool import complete_replies, grpo_rows, split_by_set
from .rank_direction import RECIPE, RECIPE_SHA, digest, encoded
from .rank_text import ROOT, TOKENIZER
from .readout import is_right, load
from .request_time import layouts
from .shuffle_reward import POOL, quantile_scores

BASE_FILES = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "generation_config.json": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
    "special_tokens_map.json": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
    "tokenizer.json": TOKENIZER,
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}
POOL_PIN = "2bc64dcd543a2e6c3a21aef7baf5c72d499fdc8059ddf4d3b8f07df4b1f8108e"
RANK_PIN = "d360d82e85f1fac1c349308e68255f54c22208876867029e8befadb1bec8ad5e"


def pinned(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Changed input {path.name}")
    return json.loads(data)


def rank_changes(rewards, right, costs):
    """Compare normal rank scores. Every error ties below all correct replies in the alternative."""
    if not any(right) or len(rewards) != len(costs):
        raise ValueError("Expected one cost per reply and at least one success")
    old = quantile_scores(rewards)
    new = quantile_scores([-n if ok else -max(costs) - 1 for n, ok in zip(costs, right, strict=True)])
    pairs = list(zip(old, new, strict=True))
    return {
        "changed_groups": int(old != new),
        "changed_best_set": int(any((x == max(old)) != (y == max(new)) for x, y in pairs)),
        "changed_scores": sum(x != y for x, y in pairs),
        "opposite_signs": sum(x * y < 0 for x, y in pairs),
        "new_zeros": sum(x != 0 and y == 0 for x, y in pairs),
        "strict_pair_reversals": sum((a - c) * (b - d) < 0 for (a, b), (c, d) in combinations(pairs, 2)),
        "constant_groups": int(len(set(new)) == 1),
    }


def render(row, tokenizer):
    # Keep the rank and comparison tests independent of the optional GPU stack.
    from halo.data.chat_render import render_chat_template  # noqa: PLC0415
    from halo.data.conversation import chat_template_kwargs  # noqa: PLC0415
    from halo.data.pipeline.prompt_completion import (  # noqa: PLC0415
        render_prompt_completions,
        tokenize_prompt_completions,
    )
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    options = chat_template_kwargs(row, False, "tools", "reasoning_effort")
    template = partial(render_chat_template, tokenizer, **options)
    prompt, completions = render_prompt_completions(
        template, row["prompt"], [("completions", turn) for turn in row["completions"]]
    )
    if prompt != template(row["prompt"], add_generation_prompt=True):
        raise ValueError("Generation and training prefixes differ")
    kwargs = {
        "truncation_mode": "keep_end",
        "joint_boundary": False,
        "eos_token_ids": resolve_eos_token_ids(tokenizer),
    }
    ids = tokenize_prompt_completions(
        prompt, completions, tokenizer, max_prompt_length=512, max_completion_length=1536, **kwargs
    )
    if ids != tokenize_prompt_completions(
        prompt, completions, tokenizer, max_prompt_length=None, max_completion_length=None, **kwargs
    ):
        raise ValueError("Recipe truncates this example")
    return ids


def measure(row, tokenizer, training_ids=None):
    text = row["reasoning"]
    reasoning = tokenizer.encode(text, add_special_tokens=False)
    answer = tokenizer.encode(row["response"], add_special_tokens=False)
    if tokenizer.decode(reasoning) != text or tokenizer.decode(answer) != row["response"]:
        raise ValueError("The saved text did not survive tokenization")
    if not reasoning or len(answer) != 1 or len(reasoning) + 8 != row["completion_tokens"]:
        raise ValueError("Expected reasoning, one final token and seven markers")
    if training_ids is not None:
        model, thinking, end, visible = tokenizer.convert_tokens_to_ids(
            ["<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>"]
        )
        expected = [model, thinking, *reasoning, end, model, visible, *answer, end, tokenizer.eos_token_id]
        if expected != training_ids:
            raise ValueError("Reconstructed tokens differ from the training sequence")
    return {
        "tokens": len(reasoning),
        "characters": len(text),
        "fields": len(text.split()),
        "lines": len(text.splitlines()),
    }


def pool_check(tokenizer):
    manifest = pinned(POOL / "manifest.json", POOL_PIN)
    if digest(RECIPE.read_bytes()) != RECIPE_SHA:
        raise ValueError("Recipe changed")
    verify_files(POOL, {k: v["sha256"] for k, v in manifest["files"].items()}, ["train_items.jsonl", "replies.jsonl"])
    items, replies = load(POOL / "train_items.jsonl"), load(POOL / "replies.jsonl")
    groups = complete_replies(items, replies)
    lookup = {r["item_id"]: r for r in items}
    splits = split_by_set(items, grpo_rows(items, replies, "credit"), validation_sets=3)
    result = {}
    for split, rows, suffix in zip(("train", "validation"), splits, ("", ".validation"), strict=True):
        if digest(encoded(rows)) != manifest["rows_built"]["grpo"]["sha256"]["grpo_rows.jsonl" + suffix]:
            raise ValueError("Changed training data")
        totals = Counter()
        changes = {name: Counter() for name in ("tokens", "characters", "fields", "lines", "answer_tokens")}
        for row in rows:
            group = groups[row["item_id"]]
            item = lookup[row["item_id"]]
            prompt, ids = render(row, tokenizer)
            if [r["seed"] for r in group] != list(range(8)) or len({tuple(seq) for seq in ids}) != 8:
                raise ValueError("Expected eight distinct completions in seed order")
            if any(len(prompt) != r["prompt_tokens"] for r in group):
                raise ValueError("Prompt count changed")
            sizes = [measure(r, tokenizer, seq) for r, seq in zip(group, ids, strict=True)]
            right = [is_right(item, r) for r in group]
            rewards = [max(0, 1 - len(seq) / 768) if ok else 0 for seq, ok in zip(ids, right, strict=True)]
            if rewards != row["rewards"]:
                raise ValueError("Rendered lengths do not reproduce the rewards")
            totals.update(
                groups=1, replies=len(group), reasoning_tokens=sum(s["tokens"] for s in sizes), correct=sum(right)
            )
            for name in changes:
                costs = [1 if name == "answer_tokens" else s[name] for s in sizes]
                changes[name].update(rank_changes(rewards, right, costs))
        result[split] = {**totals, "rank_changes": changes}
    return result


def compare(first, second, tokenizer):
    """Include every jointly stopped pair regardless of correctness. Use ratios of total counts."""
    if first.keys() != second.keys():
        raise ValueError("Mismatched pairs")
    left, right, shorter = Counter(), Counter(), Counter()
    included = denser = 0
    all_characters = Counter()
    for key, row in first.items():
        other = second[key]
        # The archived partial reasoning can be counted even when a complete turn cannot be reconstructed.
        a, b = len(row["reasoning"]), len(other["reasoning"])
        all_characters.update(first=a, second=b, second_shorter=int(b < a))
        if row["finish_reason"] != "stop" or other["finish_reason"] != "stop":
            continue
        x, y = measure(row, tokenizer), measure(other, tokenizer)
        left.update(x)
        right.update(y)
        shorter.update({k: int(y[k] < x[k]) for k in x})
        denser += y["tokens"] * x["characters"] > x["tokens"] * y["characters"]
        included += 1
    if not included:
        raise ValueError("No joint stops")
    return {
        "scheduled": len(first),
        "including_cutoffs_characters": all_characters,
        "joint_stops": included,
        "first": left,
        "second": right,
        "second_shorter": shorter,
        "second_more_tokens_per_character": denser,
        "tokens_per_character_relative_change": right["tokens"]
        * left["characters"]
        / (left["tokens"] * right["characters"])
        - 1,
    }


def audit(tokenizer):
    pool = pool_check(tokenizer)
    items, jobs = layouts()
    hashes = pinned(ROOT / "sha256.json", RANK_PIN)
    arms = []
    for arm in ("permuted", "ordinary"):
        name = f"rank-direction-1-{arm}"
        verify_files(ROOT, hashes, [f"{name}/{file}.jsonl" for file in ("items", "replies")])
        if load(ROOT / name / "items.jsonl") != items:
            raise ValueError("Changed roster")
        arms.append(index_rows(items, load(ROOT / name / "replies.jsonl"), seeds=(0,)))
    return {
        "pool": pool,
        "release_to_entry": compare(*jobs["single_job"], tokenizer),
        "shuffled_to_short": compare(*arms, tokenizer),
    }


def main():
    from transformers import AutoTokenizer  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in BASE_FILES:
            shutil.copyfile(args.base / name, target / name)
        verify_files(target, BASE_FILES, BASE_FILES)
        tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=False)
        sys.stdout.write(json.dumps(audit(tokenizer), indent=2) + "\n")


if __name__ == "__main__":
    main()
