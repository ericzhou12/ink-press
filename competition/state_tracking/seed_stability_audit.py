"""Verify SEED-STABILITY-1 receipts without loading answers or scoring model output."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from .gym_transfer_worker import unique_object

STUDY = Path(__file__).parent / "results" / "seed-stability-1"
REVISION = "489ecb29b75d255764f5d92067ee85baf459c82e"
JOBS = {"reference": "32291469", "replication": "32291481"}
ARMS = {"reference": ("release", "seed0"), "replication": ("seed2", "seed3")}
MANIFESTS = {
    "reference": "6dbe440849d4dfcf37e9c261223cd505c11484abb36a6e67cee044cffeb67076",
    "replication": "00c9f9b91d56356ac18c7fa4eaa066a08c7255adc6457aba936f18df32e32f53",
}
ROWS = (
    "bf18cab3cec101ec25eef99ec37c53a83da62a15511662488da0af9bb49fc7e0  grpo_rows.jsonl\n"
    "5553a48959df43e98a7ad7546d22d840de676df183285c70798b4a3774cf646d  grpo_rows.jsonl.validation\n"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_files(mode):
    names = ["source.revision", "mode", "bundle.sha256", "slurm.id", "timing.txt"]
    names.extend(f"{arm}.jsonl" for arm in ARMS[mode])
    if mode == "replication":
        names.extend(("checkpoint.json", "rows.sha256"))
    return names


def manifest(mode):
    path = STUDY / f"{mode}.sha256"
    if digest(path) != MANIFESTS[mode]:
        raise ValueError("Changed prelaunch manifest")
    return {name: sha for sha, name in (line.split("  ") for line in path.read_text().splitlines())}


def check_training(folder):
    if (folder / "rows.sha256").read_bytes() != ROWS.encode():
        raise ValueError("Training or validation rows differ")
    state = json.loads((folder / "checkpoint.json").read_bytes(), object_pairs_hook=unique_object)
    model = "adapter_model.safetensors"
    config = "adapter_config.json"
    trainer = "trainer_state.json"
    if set(state) != {"epoch", "global_step", "max_steps", config, model, trainer}:
        raise ValueError("Unexpected checkpoint fields")
    if any(type(state[k]) is not int or state[k] != 71 for k in ("global_step", "max_steps")):
        raise ValueError("Wrong number of optimizer steps")
    if type(state["epoch"]) not in (int, float) or state["epoch"] != 1:
        raise ValueError("Expected one epoch")
    if state[config] != manifest("replication")[f"adapter/{config}"]:
        raise ValueError("Wrong adapter configuration")
    if not all(isinstance(state[k], str) and re.fullmatch("[0-9a-f]{64}", state[k]) for k in (trainer, model)):
        raise ValueError("Invalid checkpoint digest")
    if state[model] in {manifest(m)[f"adapter/{model}"] for m in JOBS}:
        raise ValueError("Seed 3 repeats an earlier checkpoint")


def prompt_lengths(path, ids):
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in path.read_bytes().splitlines()]
    if [r["item_id"] for r in rows] != ids:
        raise ValueError("Incomplete or out-of-order replies")
    for r in rows:
        if type(r["seed"]) is not int or r["seed"] != 0 or r["error"] is not None:
            raise ValueError("Failed request or changed decoding seed")
        attempts = r["attempts"]  # Local generation emits null, without an API retry loop.
        if attempts is not None and (type(attempts) is not int or attempts != 1):
            raise ValueError("Unexpected retry")
        if any(r[k] is not None and not isinstance(r[k], str) for k in ("response", "reasoning", "malformed")):
            raise ValueError("Invalid reply field")
        if type(r["prompt_tokens"]) is not int or r["prompt_tokens"] <= 0:
            raise ValueError("Invalid prompt length")
        n = r["completion_tokens"]
        if type(n) is not int or not 1 <= n <= 768 or r["finish_reason"] not in ("stop", "length"):
            raise ValueError("Invalid completion metadata")
        if r["finish_reason"] == "length" and n != 768:
            raise ValueError("Unexpected cutoff length")
        t = r["seconds"]
        if type(t) not in (float, int) or not math.isfinite(t) or t <= 0:
            raise ValueError("Invalid generation time")
    return [r["prompt_tokens"] for r in rows]


def audit_job(folder, mode):
    # Construct the allowlist locally. Never open a path supplied in a remote checksum file.
    files = receipt_files(mode)
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {*files, "finished.sha256"}:
        raise ValueError("Unexpected or incomplete archive")
    if any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError("Linked or nonregular evidence")
    expected = "".join(f"{digest(folder / f)}  {f}\n" for f in files)
    if (folder / "finished.sha256").read_bytes() != expected.encode():
        raise ValueError("Terminal checksums differ")
    pins = manifest(mode)
    if digest(folder / "bundle.sha256") != MANIFESTS[mode]:
        raise ValueError("Wrong bundle")
    for name, value in (("source.revision", REVISION), ("mode", mode), ("slurm.id", JOBS[mode])):
        if (folder / name).read_bytes() != (value + "\n").encode():
            raise ValueError(f"Unexpected {name}")
    for name in ("inputs.jsonl", "inner.sh", "run.sh"):
        if digest(STUDY / name) != pins[name]:
            raise ValueError(f"Changed {name}")
    phases = list(ARMS[mode])
    if mode == "replication":
        phases.insert(0, "train")
        check_training(folder)
    timing = [line.split("=") for line in (folder / "timing.txt").read_text().splitlines()]
    if [k for k, _ in timing] != [f"{phase}_{edge}" for phase in phases for edge in ("start", "end")]:
        raise ValueError("Incomplete timing sequence")
    times = [int(v) for _, v in timing]
    if times != sorted(times) or times[0] <= 0 or not 0 < times[-1] - times[0] <= 10800:
        raise ValueError("Invalid job duration")
    ids = [json.loads(line)["item_id"] for line in (STUDY / "inputs.jsonl").read_bytes().splitlines()]
    if len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("Invalid input roster")
    counts = [prompt_lengths(folder / f"{arm}.jsonl", ids) for arm in ARMS[mode]]
    if counts[0] != counts[1]:
        raise ValueError("Different prompt lengths within a job")
    return counts[0]


def audit(root, mode=None):
    modes = [mode] if mode else list(JOBS)
    counts = [audit_job(root / m, m) for m in modes]
    if counts[0] != counts[-1]:
        raise ValueError("Different prompt lengths across jobs")
    return {
        "revision": REVISION,
        "jobs": {m: JOBS[m] for m in modes},
        "receipt_sha256": {m: digest(root / m / "finished.sha256") for m in modes},
        "arms": [arm for m in modes for arm in ARMS[m]],
        "requests_per_arm": len(counts[0]),
        "prompt_tokens_per_arm": sum(counts[0]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=JOBS, help="Check just one finished job before the other arrives.")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.root, args.mode), indent=2) + "\n")
