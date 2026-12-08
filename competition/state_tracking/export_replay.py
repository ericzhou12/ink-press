"""Compare six saved local replies after a merge with the unmerged rehearsal. No model or network access.

python -BS -m competition.state_tracking.export_replay SMOKE_ROOT MERGED_EVAL ABSOLUTE_MODEL_PATH
The last argument is the original path recorded by evaluate. Check the export's provenance separately.
"""

import argparse
import json
import sys
from pathlib import Path

from .evaluate import build_report
from .paired_readout import FIELDS, index_rows
from .readout import is_right, load
from .rehearsal_audit import audit


def compare_export(smoke: Path, merged: Path, model: str) -> dict:
    """Only pair a complete, single-seed local model evaluation with the audited rehearsal."""
    before = audit(smoke)["adapter"]
    adapter = smoke / "adapter"
    if not Path(model).is_absolute():
        raise ValueError("Expected the original absolute path to the merged model")
    if (merged / "items.jsonl").read_bytes() != (adapter / "items.jsonl").read_bytes():
        raise ValueError("Different prompts in merged evaluation")
    items = load(adapter / "items.jsonl")
    original = load(adapter / "replies.jsonl")
    rows = load(merged / "replies.jsonl")
    if list(index_rows(items, rows, seeds=[0])) != [(item["item_id"], 0) for item in items]:
        raise ValueError("Changed reply order after export")
    # The audited release has the same settings and no adapter hashes. Replace its identity and outcomes.
    expected = json.loads((smoke / "release/report.json").read_bytes())
    expected.update(model=model, model_revision=None, adapter=None)
    expected.update(build_report(items, rows, [0]))
    report = json.loads((merged / "report.json").read_bytes())
    if json.dumps(report, sort_keys=True) != json.dumps(json.loads(json.dumps(expected)), sort_keys=True):
        raise ValueError("Unexpected merged model, settings or report")
    pairs = []
    for item, old, new in zip(items, original, rows, strict=True):
        if old["prompt_tokens"] != new["prompt_tokens"]:
            raise ValueError("Prompt token count changed after export")
        pairs.append(
            {
                "item_id": item["item_id"],
                "correct": [is_right(item, old), is_right(item, new)],
                "generated_tokens": [old["completion_tokens"], new["completion_tokens"]],
                "stop_reasons": [old["finish_reason"], new["finish_reason"]],
                "changed_fields": [name for name in FIELDS if old[name] != new[name]],
            }
        )
    return {
        "order": ["unmerged", "merged"],
        "correct": [before["correct"], sum(pair["correct"][1] for pair in pairs)],
        "cutoffs": [before["cutoffs"], report["cut_off"]],
        "generated_tokens": [before["generated_tokens"], sum(r["completion_tokens"] for r in rows)],
        "correct_to_wrong": sum(p["correct"] == [True, False] for p in pairs),
        "wrong_to_correct": sum(p["correct"] == [False, True] for p in pairs),
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke", type=Path)
    parser.add_argument("merged", type=Path)
    parser.add_argument("model")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(compare_export(args.smoke, args.merged, args.model), indent=2) + "\n")
