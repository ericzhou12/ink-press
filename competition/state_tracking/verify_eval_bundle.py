"""Check a staged evaluation directory without loading models or scoring replies.

python -BS -m competition.state_tracking.verify_eval_bundle DIRECTORY [--writeup URL]
Add --load without -S to exercise local Hugging Face split inference as well.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from . import generator, machine, stage_eval_sets


def check_rows(rows, split):
    original = generator.generate(split, stage_eval_sets.N_SETS, stage_eval_sets.ITEM_SEED)
    if len(original) != 60 or rows != original:
        raise ValueError(f"Changed rows or ordering in {split}")
    reordered = 0
    for row, fresh in zip(rows, original, strict=True):
        program, query = row["program"], row["query"]
        if str(machine.run(**program)[query]) != row["expected"]:
            raise ValueError("Stored program disagrees with expected answer")
        if len(machine.depends_on(program["operations"], query)) != row["depth"]:
            raise ValueError("Stored dependency depth differs")
        # The JSONL writer sorts object keys, but the first sentence uses the sampled bin order.
        # Verify the message itself and check that only this ordering explains any render difference.
        message = row["messages"][1]["content"]
        start = {name: program["start"][name] for name in fresh["program"]["start"]}
        if generator.render(split, program | {"start": start}, query) != message:
            raise ValueError("Stored message differs from the generated program")
        reordered += generator.render(split, program, query) != message
    return {"verified_messages": len(rows), "different_if_rendered_from_stored_order": reordered}


def verify(folder: Path, writeup: str | None = None, *, load: bool = False) -> dict:
    expected = stage_eval_sets.contents(writeup)
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(expected):
        raise ValueError("Expected only the staged card and two evaluation files")
    for name, content in expected.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content.encode():
            raise ValueError(f"Changed or linked file: {name}")
    files = {Path(name).stem: (name, split) for name, (split, _) in stage_eval_sets.FILES.items()}
    if load:
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        from datasets import load_dataset  # noqa: PLC0415  optional local check in the Halo environment

        loaded = load_dataset(str(folder.resolve()))
        if set(loaded) != set(files):
            raise ValueError("Unexpected evaluation split names")
    report = {}
    for label, (name, split) in files.items():
        rows = loaded[label].to_list() if load else [json.loads(line) for line in expected[name].splitlines()]
        report[label] = check_rows(rows, split)
    return {"loaded": load, "splits": report, "inference_field": "messages"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--writeup", help="same article address used for staging, omitted for a draft")
    parser.add_argument("--load", action="store_true", help="also check local split inference via datasets")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(verify(args.directory, args.writeup, load=args.load), indent=2) + "\n")
