"""WEIGHT-EDIT-1 runs five independent model processes and saves ungraded replies."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from .crux_modal import ADAPTERS, verify_host
from .modal_app import PROJECT, RELEASE_SNAPSHOT, image, volume, volumes
from .paired_readout import index_rows
from .readout import load
from .weight_edit import create_adapter
from .weight_roster import STUDY, check, project, roster

LABEL = "weight-edit-1"
ORDER = ("original", "late", "matched", "half", "strong")
TIMEOUT = 13200
app = modal.App("halo-weight-edit-1")


def manifest(name):
    return json.loads((STUDY / name).read_text())


def prepare(source, target):
    """Reproduce the frozen BF16 weights and keep the original processor in every arm."""
    edits, processor = manifest("edits.json"), manifest("processor.json")
    if set(processor) != {"chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json"}:
        raise ValueError("Unexpected processor files")
    if {p.name for p in source.iterdir()} != set(processor) | {"adapter_model.safetensors", "adapter_config.json"}:
        raise ValueError("Unexpected checkpoint contents")
    reports = {}
    for arm in ORDER:
        dest = target / arm
        report = create_adapter(source, dest, arm)
        for field in ("weights_sha256", "config_sha256", "changed_matrices", "source_weights_sha256"):
            if report[field] != edits[arm][field]:
                raise ValueError(f"Wrong {field} for {arm}")
        for name, digest in processor.items():
            data = (source / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Changed processor file {name}")
            (dest / name).write_bytes(data)
        reports[arm] = report
    return reports


def command(out, adapters, arm):
    if arm not in ORDER:
        raise ValueError("Unknown adapter")
    args = ["python", "-u", "-m", "competition.role_conflict.replies", "--local-model", str(RELEASE_SNAPSHOT)]
    args += ["--adapter", str(adapters / arm), "--items", str(out / "inputs.jsonl")]
    args += ["--out", str(out / arm / "replies.jsonl"), "--seeds", "0", "--temperature", "0.7"]
    return [
        *args,
        "--max-tokens",
        "768",
        "--concurrency",
        "1",
        "--retries",
        "1",
        "--extra-body",
        '{"reasoning_effort":"minimal"}',
    ]


def run_arm(args, path, start):
    end = start + TIMEOUT - 120
    if time.monotonic() >= end:
        raise TimeoutError("No time for another arm")
    with subprocess.Popen(args, cwd="/workspace") as process:
        try:
            while process.poll() is None:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Preserving partial results")
                try:
                    process.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    n = len(path.read_bytes().splitlines()) if path.exists() else 0
                    sys.stdout.write(f"{LABEL} {path.parent.name} {n}/36\n")
                    sys.stdout.flush()
                    volume.commit()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)


def measure(revision, start, out, source, adapters):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full revision")
    items = roster()
    if check(items) != manifest("roster.json"):
        raise ValueError("Changed roster")
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.jsonl").write_bytes(project(items))
    commands = {arm: command(out, adapters, arm) for arm in ORDER}
    job = {"revision": revision, "hardware": "H200", "timeout": TIMEOUT, "order": ORDER, "commands": commands}
    (out / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    volume.commit()
    try:
        verify_host()
        reports = prepare(source, adapters)
        (out / "adapters.json").write_text(json.dumps(reports, indent=2) + "\n")
        volume.commit()
        counts = None
        for arm in ORDER:
            (out / arm).mkdir()
            path = out / arm / "replies.jsonl"
            run_arm(commands[arm], path, start)
            rows = load(path)
            index_rows(items, rows, seeds=[0])
            if [r["item_id"] for r in rows] != [item["item_id"] for item in items]:
                raise ValueError("Different collection order")
            current = [r["prompt_tokens"] for r in rows]
            if counts is not None and current != counts:
                raise ValueError("Prompt token counts differ")
            counts = current
            volume.commit()
        job["elapsed_seconds"] = time.monotonic() - start
        (out / "finished.json").write_text(json.dumps(job, indent=2) + "\n")
    finally:
        volume.commit()


@app.function(
    image=image,
    volumes=volumes,
    gpu="H200",
    cpu=(4, 4),
    memory=(16384, 65536),
    env={"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    startup_timeout=420,
    timeout=TIMEOUT,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def collect(revision: str) -> None:
    start = time.monotonic()
    os.chdir("/workspace")
    volume.reload()
    with TemporaryDirectory(dir="/tmp") as target:
        measure(
            revision, start, PROJECT / "evals" / LABEL, PROJECT / "checkpoints" / ADAPTERS["grpo"][0], Path(target)
        )
