"""Run one pre-registered SHUFFLE-1 arm on a single, time-limited H200.

After checking the workspace grant and absence of competing jobs, run once per arm:
modal run --detach -m competition.state_tracking.shuffle_modal::run --arm shuffle-1
modal run --detach -m competition.state_tracking.shuffle_modal::run --arm true-1

The two runs save raw development replies without grading or retrying them.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.state_tracking.crux_modal import verify_host
from competition.state_tracking.modal_app import (
    DATA,
    PACKAGE,
    PROJECT,
    RECIPES,
    RELEASE_SNAPSHOT,
    ROOT,
    dataset,
    image,
    train,
    volume,
    volumes,
)
from competition.state_tracking.shuffle_readout import DEV, ROSTER
from competition.state_tracking.shuffle_reward import POOL, build

app = modal.App("halo-shuffle-1")
SEEDS = {"shuffle-1": 0, "true-1": 1}
RECIPE = "003b08ccea0be58520073e747dee6ac59428aca1800887b42c179673c58409e8"
TIMEOUT = 8400


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(arm: str, target: Path) -> tuple[Path, dict]:
    """Reconstruct only the training split and its fixed validation rows. Validate before GPU use."""
    if arm not in SEEDS:
        raise ValueError("Unregistered SHUFFLE-1 arm")
    recipe = Path(PACKAGE) / RECIPES["grpo"][1]
    if sha(recipe) != RECIPE or sha(DEV / "release/items.jsonl") != ROSTER:
        raise ValueError("Changed recipe or development roster")
    audit = json.loads((DEV.parent / "shuffle-1/audit.json").read_text())
    if arm == "shuffle-1":
        build(target)
        rows, expected = target / "shuffle_rows.jsonl", audit["sha256"]
    else:
        target.mkdir(parents=True, exist_ok=False)
        rows, expected = target / "grpo_rows.jsonl", audit["original_sha256"]
        items = str(POOL / "train_items.jsonl")
        cmd = [sys.executable, "-m", "competition.state_tracking.pool", "--items", items]
        cmd += ["--source", "plain", items, str(POOL / "replies.jsonl"), "--out", str(rows), "--validation-sets", "3"]
        subprocess.run(cmd, check=True)
    hashes = {name: sha(target / name) for name in expected}
    if hashes != expected:
        raise ValueError("Registered data do not match")
    return rows, {"arm": arm, "training_seed": SEEDS[arm], "recipe_sha256": RECIPE, "data_sha256": hashes}


def requests_for(out: Path, checkpoint: Path) -> list[str]:
    items = (DEV / "release/items.jsonl").read_bytes()
    if hashlib.sha256(items).hexdigest() != ROSTER:
        raise ValueError("Changed roster")
    (out / "items.jsonl").write_bytes(items)
    inputs = out / "inputs.jsonl"
    with inputs.open("x") as stream:
        for line in items.splitlines():
            item = json.loads(line)
            stream.write(json.dumps({k: item[k] for k in ("item_id", "messages")}) + "\n")
    args = ["python", "-u", "-m", "competition.role_conflict.replies", "--local-model", str(RELEASE_SNAPSHOT)]
    args += ["--adapter", str(checkpoint), "--items", str(inputs), "--out", str(out / "replies.jsonl")]
    args += ["--seeds", "0", "--temperature", "0.7", "--max-tokens", "768", "--concurrency", "1"]
    return [*args, "--retries", "1", "--extra-body", '{"reasoning_effort":"minimal"}']


@app.function(
    image=image,
    volumes=volumes,
    gpu="H200",
    cpu=(4, 4),
    memory=(16384, 65536),
    env={"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    timeout=TIMEOUT,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def collect(arm: str, revision: str) -> None:
    started = time.monotonic()
    os.chdir("/workspace")
    if arm not in SEEDS:
        raise ValueError("Unregistered arm")
    verify_host()
    os.environ["HF_DATASETS_CACHE"] = f"/tmp/{arm}-datasets"
    for folder in (ROOT / "tmp", ROOT / "hf/datasets"):
        folder.mkdir(parents=True, exist_ok=True)
    out = PROJECT / "evals" / arm
    checkpoint = PROJECT / "checkpoints" / arm / "checkpoint-71"
    prepared = DATA / f"{arm}-source"
    if any(p.exists() for p in (checkpoint.parent, prepared, DATA / arm, PROJECT / "tmp" / f"{arm}-baked")):
        raise FileExistsError("Refusing to replace previous work")
    out.mkdir(parents=True, exist_ok=False)
    volume.commit()
    try:
        rows, record = prepare(arm, prepared)
        record["revision"] = revision
        (out / "training.json").write_text(json.dumps(record, indent=2) + "\n")
        dataset.local(rows=str(rows.relative_to(DATA)), name=arm)
        train.local(dataset=arm, run=arm, overrides=f"--seed={SEEDS[arm]}" if SEEDS[arm] else "")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != 71 or state["max_steps"] != 71:
            raise ValueError("Unexpected optimizer step count")
        files = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json")
        record["checkpoint_sha256"] = {name: sha(checkpoint / name) for name in files}
        record["steps"] = state["global_step"]
        record["seconds_through_training"] = time.monotonic() - started
        args = requests_for(out, checkpoint)
        record["collection"] = args
        (out / "training.json").write_text(json.dumps(record, indent=2) + "\n")
        settings = {
            "model": str(RELEASE_SNAPSHOT),
            "adapter": str(checkpoint),
            "temperature": 0.7,
            "seeds": [0],
            "extra_body": {"reasoning_effort": "minimal"},
            "max_tokens": 768,
            "generated": {
                "split": "dev",
                "item_seed": 0,
                "n_sets": 10,
                "draft_sentence": False,
                "sha256": ROSTER,
                "roster_sha256": ROSTER,
            },
        }
        (out / "report.json").write_text(json.dumps(settings, indent=2) + "\n")
        volume.commit()
        path = out / "replies.jsonl"
        with subprocess.Popen(args) as process:
            while process.poll() is None:
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    n = path.read_bytes().count(b"\n") if path.exists() else 0
                    sys.stdout.write(f"{arm} {n}/60 replies after {elapsed:.0f}s\n")
                    sys.stdout.flush()
                    if elapsed > TIMEOUT - 125:
                        process.kill()
                        process.wait()
                    volume.commit()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)
        replies = [json.loads(line) for line in path.read_bytes().splitlines()]
        ids = [json.loads(line)["item_id"] for line in (out / "inputs.jsonl").read_bytes().splitlines()]
        if [(r["item_id"], r["seed"]) for r in replies] != [(uid, 0) for uid in ids] or any(
            r["error"] for r in replies
        ):
            raise ValueError("Incomplete evaluation. Retain partial replies without replacements.")
    finally:
        volume.commit()


@app.local_entrypoint()
def run(arm: str) -> None:
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise RuntimeError("Launch only from a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with TemporaryDirectory() as tmp:
        prepare(arm, Path(tmp) / "rows")
    collect.remote(arm, revision)
