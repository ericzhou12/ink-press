"""Check saved development outputs against DEV-EVAL-1, without inference or network access.

Supply a root containing release/ and adapter/ as written by evaluate, both with
--split dev --n-sets 1 --seeds 0 --expect-sha256 ROSTER. Pass both adapter
checksum options to evaluate on the second arm. Check the origin and revision of
the downloaded artifacts separately. These results are a replay of known items.

With ROOT --full OWNER/REPO COMMIT, audit the completed three-seed reproduction
instead. Keep the downloaded checkpoint in ROOT. Check access separately.
Before allocating a GPU, run with --check-adapter ADAPTER_DIR instead of the
output root to verify the six inference files against the seed-0 checkpoint.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from .evaluate import ADAPTER_CONFIG, ADAPTER_WEIGHTS, build_report, dump, release_of_recipe
from .generator import generate
from .paired_readout import ARMS, DEV, FIELDS, SEEDS, index_rows, reference, summarize
from .readout import load
from .reward_transfer_worker import PROCESSOR, sha256

ROSTER = "166689c0858e9920af3cb5b7966c326c425066f5463039b3e053b2faf632a67a"
ADAPTER = {
    ADAPTER_WEIGHTS: "452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee",
    ADAPTER_CONFIG: "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0",
}


def check_adapter(folder: Path) -> dict[str, str]:
    """Check a staged inference copy, including the processor that can override the base tokenizer."""
    pins = ADAPTER | PROCESSOR
    extra = {p.name for p in folder.iterdir()} - pins.keys() - {"README.md", ".gitattributes", "LICENSE", "LICENSE.md"}
    if extra:
        raise ValueError(f"Unexpected files in the rehearsal copy: {sorted(extra)}")
    for name, expected in pins.items():
        path = folder / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or changed rehearsal file: {name}")
    return pins


def audit(root: Path, *, full: tuple[str, str] | None = None):
    n_sets, seeds = (10, SEEDS) if full else (1, [0])
    items = generate("dev", n_sets, 0)
    blob = dump(items).encode()
    archived = load(DEV / "release/items.jsonl")
    roster = sha256(DEV / "release/items.jsonl") if full else ROSTER
    if hashlib.sha256(blob).hexdigest() != roster or items != (archived if full else archived[:6]):
        raise ValueError("Unexpected development subset")
    output = {}
    arms, reports = {}, {}
    # Rehearse the manifest's Hub command. Local directories have no recorded Hub revision.
    model, revision = release_of_recipe()
    if full:
        inputs = {
            "mode": "full",
            "base": model,
            "base_revision": revision,
            "adapter": full[0],
            "adapter_revision": full[1],
            "sha256": check_adapter(root / "checkpoint"),
            "roster_sha256": roster,
            "seeds": seeds,
        }
        require_record(root / "inputs.json", inputs)
    for name, ref in ARMS.items():
        folder = root / name
        if (folder / "items.jsonl").read_bytes() != blob:
            raise ValueError(f"Different prompts in {name}")
        rows = load(folder / "replies.jsonl")
        current = index_rows(items, rows, seeds=seeds)
        if list(current) != [(item["item_id"], seed) for seed in seeds for item in items]:
            raise ValueError(f"Changed reply order in {name}")
        previous, _ = reference(ref, archived)
        report = json.loads((folder / "report.json").read_bytes())
        if (report.get("model"), report.get("model_revision")) != (model, revision):
            raise ValueError(f"Expected the recipe's pinned Hub model for {name}")
        if name == "adapter":
            if not isinstance(report["adapter"], str) or not report["adapter"]:
                raise ValueError("Missing adapter")
        elif report["adapter"] is not None:
            raise ValueError("Expected an unmodified release")
        generated = {
            "split": "dev",
            "n_sets": n_sets,
            "item_seed": 0,
            "draft_sentence": False,
            "length": 12,
            "n_bins": 4,
            "roster_sha256": roster,
            "sha256": roster,
        }
        if name == "adapter":
            generated.update({f"sha256 of {key}": value for key, value in ADAPTER.items()})
        expected = {
            "temperature": 0.7,
            "max_tokens": 768,
            "extra_body": {"reasoning_effort": "minimal"},
            "generated": generated,
            "seeds": seeds,
            **build_report(items, rows, seeds),
        }
        actual = {k: report[k] for k in expected}
        if json.dumps(actual, sort_keys=True) != json.dumps(json.loads(json.dumps(expected)), sort_keys=True):
            raise ValueError(f"Unexpected settings or inconsistent report for {name}")
        if any(r["prompt_tokens"] != previous[k]["prompt_tokens"] for k, r in current.items()):
            raise ValueError(f"Prompt token counts changed for {name}")
        mismatch = {field: sum(row[field] != previous[k][field] for k, row in current.items()) for field in FIELDS}
        output[name] = {
            "correct": round(report["right"] * len(rows)),
            "cutoffs": report["cut_off"],
            "generated_tokens": sum(r["completion_tokens"] for r in rows),
            "differences_from_archive": mismatch,
        }
        arms[name], reports[name] = current, report
    if full:
        result = summarize(items, arms, seeds)
        changed = {key: [reports[name][key] for name in ARMS] for key in ("adapter", "extra_body")}
        changed["draft_sentence"] = [False, False]
        paired = {"changed": changed, **result["paired"]}
        require_record(root / "compare.json", paired)
        path = root / "finished.json"
        seconds = json.loads(path.read_bytes())["elapsed_seconds"]
        # evaluate collects with concurrency one, and the wrapper waits for each arm to exit.
        request_seconds = math.fsum(row["seconds"] for arm in arms.values() for row in arm.values())
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < request_seconds:
            raise ValueError("Invalid elapsed time")
        means = {name: reports[name]["mean_credit"] for name in ARMS}
        require_record(path, {"mode": "full", "mean_credit": means, "paired": paired, "elapsed_seconds": seconds})
        output.update(
            mean_credit=means, paired=result["paired"], elapsed_seconds=seconds, request_seconds=request_seconds
        )
    return output


def require_record(path: Path, expected: dict) -> None:
    """Compare JSON types as well as values so that false cannot stand in for seed zero."""
    if json.dumps(json.loads(path.read_bytes()), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Inconsistent {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("root", type=Path, nargs="?")
    mode.add_argument("--check-adapter", type=Path, metavar="ADAPTER_DIR")
    parser.add_argument("--full", nargs=2, metavar=("OWNER/REPO", "COMMIT"))
    args = parser.parse_args()
    if args.check_adapter and args.full:
        parser.error("--full requires the paired output root")
    result = (
        check_adapter(args.check_adapter)
        if args.check_adapter
        else audit(args.root, full=tuple(args.full) if args.full else None)
    )
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
