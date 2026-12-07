"""Score saved CRUXEval-O answers as single, type-sensitive Python literals without executing any code.

Run with python -m competition.state_tracking.crux_score --key KEY --release BASE --grpo RL [--sft SFT].
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import math
import sys
import tokenize
from collections import Counter
from itertools import combinations
from statistics import mean

from .readout import interval_over_sets, load

CAP = 768
MAX_CHARS = 1024
MAX_NODES = 256


def _typed(value):
    """Keep True, 1 and 1.0 distinct even inside a list or an unordered dictionary."""
    if isinstance(value, dict):
        return dict, frozenset((_typed(k), _typed(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_typed, value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite number")
    return type(value), value


def literal(text: str) -> tuple:
    """Return a typed literal or raise ValueError for prose, expressions or oversized input."""
    if not isinstance(text, str) or len(text) > MAX_CHARS:
        raise ValueError("Missing or oversized literal")
    text = text.strip()
    try:
        previous = None
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT or token.type == previous == tokenize.STRING:
                raise ValueError("Expected one literal without commentary or string concatenation")
            if token.type != tokenize.NL:
                previous = token.type
        tree = ast.parse(text, mode="eval")
        allowed = (
            ast.Expression,
            ast.Constant,
            ast.List,
            ast.Tuple,
            ast.Dict,
            ast.Load,
            ast.UnaryOp,
            ast.USub,
            ast.UAdd,
        )
        for count, node in enumerate(ast.walk(tree), 1):
            if count > MAX_NODES or not isinstance(node, allowed):
                raise ValueError("Expected a bounded Python literal")
        return _typed(ast.literal_eval(tree))
    except (SyntaxError, TypeError, RecursionError, tokenize.TokenError, OverflowError) as exc:
        raise ValueError("Malformed literal") from exc


def _grade(expected: tuple, row: dict) -> str:
    if row.get("error"):
        return "failed"
    if row.get("finish_reason") == "length":
        return "cut_off"
    if row.get("finish_reason") != "stop":
        return "abnormal_stop"
    try:
        answer = literal(row.get("response"))
    except ValueError:
        return "format_error"
    return "correct" if answer == expected else "wrong_literal"


def _observations(key: dict, rows: list[dict]) -> tuple[dict, dict]:
    counts = Counter()
    seen, observed = set(), {}
    for row in rows:
        uid = row["item_id"]
        if uid not in key or uid in seen or type(row.get("seed")) is not int or row["seed"] != 0:
            raise ValueError(f"Unexpected item, duplicate or seed for {uid!r}")
        seen.add(uid)
        status = _grade(key[uid], row)
        counts[status] += 1
        if status == "failed":
            continue
        generated, prompt = row.get("completion_tokens"), row.get("prompt_tokens")
        if type(generated) is not int or not 0 < generated <= CAP or type(prompt) is not int or prompt < 0:
            raise ValueError(f"Invalid token counts for {uid!r}")
        right = status == "correct"
        observed[uid] = {
            "accuracy": int(right),
            "credit": (CAP - generated) / CAP if right else 0,
            "generated_tokens": generated,
            "total_tokens": prompt + generated,
        }
    return observed, {
        "absent": len(key) - len(seen),
        "failed": counts["failed"],
        "cut_off": counts["cut_off"],
        "abnormal_stop": counts["abnormal_stop"],
        "format_error": counts["format_error"],
        "wrong_literal": counts["wrong_literal"],
    }


def _summary(rows: dict, ids: set) -> dict:
    result = {"graded": len(ids), "correct": sum(rows[i]["accuracy"] for i in ids)}
    for metric in ("accuracy", "credit", "generated_tokens", "total_tokens"):
        result[metric] = mean(rows[i][metric] for i in ids) if ids else None
    return result


def _paired(first: dict, second: dict, planned: int) -> dict:
    common = first.keys() & second.keys()
    right = {i for i in common if first[i]["accuracy"] and second[i]["accuracy"]}
    result = {
        "both_graded": len(common),
        "first": _summary(first, common),
        "second": _summary(second, common),
        "both_correct": {"first": _summary(first, right), "second": _summary(second, right)},
        "first_right_only": sum(first[i]["accuracy"] for i in common - right),
        "second_right_only": sum(second[i]["accuracy"] for i in common - right),
    }
    for metric in ("accuracy", "credit"):
        changes = {i: second[i][metric] - first[i][metric] for i in common}
        # For each absent or failed request allow any outcome from zero to one.
        net = sum(r[metric] for r in second.values()) - sum(r[metric] for r in first.values())
        result[metric] = {
            "difference": mean(changes.values()) if common else None,
            "interval": interval_over_sets({i: [delta] for i, delta in changes.items()}),
            "bounds_with_missing": [(net - (planned - len(first))) / planned, (net + planned - len(second)) / planned],
        }
    return result


def score(keys: list[dict], replies: dict[str, list[dict]]) -> dict:
    """Use all available pairs for each comparison and the intersection for the all-model table."""
    key = {k["item_id"]: literal(k["expected"]) for k in keys}
    if not key or len(key) != len(keys):
        raise ValueError("Empty key or duplicate key item")
    observations, arms = {}, {}
    common = set(key)
    for name, rows in replies.items():
        obs, counts = _observations(key, rows)
        observations[name] = obs
        arms[name] = {**counts, **_summary(obs, set(obs))}
        common.intersection_update(obs)
    return {
        "planned_per_arm": len(key),
        "cap": CAP,
        "arms": arms,
        "common_items": {name: _summary(obs, common) for name, obs in observations.items()},
        "paired": {
            f"{second}_vs_{first}": _paired(observations[first], observations[second], len(key))
            for first, second in combinations(("release", "sft", "grpo"), 2)
            if first in observations and second in observations
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--grpo", required=True)
    parser.add_argument("--sft")
    paths = vars(parser.parse_args())
    keys = load(paths.pop("key"))
    result = score(keys, {name: load(path) for name, path in paths.items() if path})
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
