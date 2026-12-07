"""Check the saved MIT rehearsal against the original training and development evidence."""

import hashlib
import json
import sys
from pathlib import Path

from competition.state_tracking.readout import grade, load

D = Path(__file__).resolve().parent
RAW = D / "raw"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, what):
    if not condition:
        raise ValueError(what)


def hashes(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    require(len({name for _, name in rows}) == len(rows), "Repeated digest entry")
    return {name: digest for digest, name in rows}


def check():
    manifest = hashes(RAW / "finished.sha256")
    require(set(manifest) == {"replies.jsonl", "checkpoint.json", "timing.txt", "rows.sha256"}, "Wrong outputs")
    for name, digest in manifest.items():
        require(hashlib.sha256((RAW / name).read_bytes()).hexdigest() == digest, name)
    require(
        hashes(RAW / "rows.sha256") == read(D.parent / "pool-st-1/manifest.json")["rows_built"]["grpo"]["sha256"],
        "Training rows changed",
    )
    checkpoint = read(RAW / "checkpoint.json")
    original = read(D.parent / "weight-edit-1/edits.json")["original"]
    require(checkpoint["global_step"] == checkpoint["max_steps"] == 71, "Incomplete training")
    dev = D.parent / "dev-eval-1"
    for name in ("e-grpo-1/items.jsonl", "e-grpo-1/replies.jsonl"):
        require(
            hashlib.sha256((dev / name).read_bytes()).hexdigest() == read(dev / "manifest.json")["sha256"][name], name
        )
    items = load(dev / "e-grpo-1/items.jsonl")[:6]
    require(load(D / "inputs.jsonl") == [{k: i[k] for k in ("item_id", "messages")} for i in items], "Changed prompts")
    before, after = load(dev / "e-grpo-1/replies.jsonl")[:6], load(RAW / "replies.jsonl")
    results = {}
    for label, rows in (("modal", before), ("mit", after)):
        require([(r["item_id"], r["seed"]) for r in rows] == [(i["item_id"], 0) for i in items], "Unexpected roster")
        scores = grade(items, rows)
        require(len(scores) == 6 and None not in scores.values(), "Incomplete grades")
        results[label] = {"right": sum(scores.values()), "tokens": sum(r["completion_tokens"] for r in rows)}
    times = {k: int(v) for k, v in (line.split("=") for line in (RAW / "timing.txt").read_text().splitlines())}
    require(times["train_start"] < times["train_end"] < times["eval_end"], "Unexpected timing order")
    return {
        "training_command_seconds": times["train_end"] - times["train_start"],
        "six_item_check_seconds": times["eval_end"] - times["train_end"],
        "identical_weights": checkpoint["adapter_model.safetensors"] == original["source_weights_sha256"],
        "identical_config": checkpoint["adapter_config.json"] == original["config_sha256"],
        "scores": results,
        "identical_except_seconds": sum(
            (a | {"seconds": None}) == (b | {"seconds": None}) for a, b in zip(before, after, strict=True)
        ),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(check(), indent=2) + "\n")
