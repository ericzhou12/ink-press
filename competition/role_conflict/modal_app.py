"""Modal entry points for the role-conflict project: fetch the release, score a checkpoint, train, merge.

From the root of the checkout, after `modal setup`:

  modal run competition/role_conflict/modal_app.py::download
  modal volume put halo-runs /tmp/role_conflict/dev_full.jsonl /role_conflict/data/dev_full.jsonl
  modal run competition/role_conflict/modal_app.py::evaluate --label base-none --items dev_full.jsonl
  modal run competition/role_conflict/modal_app.py::preflight --dataset sft_balanced.jsonl
  modal run competition/role_conflict/modal_app.py::bake --dataset sft_balanced.jsonl --name sft_balanced_masked
  modal run competition/role_conflict/modal_app.py::train --dataset sft_balanced_masked --run balanced --max-steps 10
  modal run competition/role_conflict/modal_app.py::merge --run balanced
  modal run competition/role_conflict/modal_app.py::evaluate --label balanced-none --items dev_full.jsonl \
      --checkpoint role_conflict/merged/balanced

Item and dataset files are read from role_conflict/data on the volume (`modal volume put halo-runs FILE
/role_conflict/data/FILE`), and every result lands under role_conflict/ there (`modal volume get`).
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # Hopper: H100 and H200
# Inkling-2-Mini is served by vLLM main only, so the server is a nightly build, pinned by digest (2026-12-02).
VLLM_IMAGE = "vllm/vllm-openai@sha256:a57f7e1d94c31e332f8845d5cd4387606521d4bdec7ae7a15c1636c8d6d65078"
RELEASE = "thinkingmachines/Inkling-2-Mini"
RELEASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TRAIN_GPU = os.environ.get("ROLE_CONFLICT_TRAIN_GPU", "H200")
TRAIN_TIMEOUT_S = int(os.environ.get("ROLE_CONFLICT_TRAIN_TIMEOUT_S", 6 * 3600))  # a hard stop on GPU spend
SERVE_GPU = os.environ.get("ROLE_CONFLICT_SERVE_GPU", "H100")
ROOT = Path("/mnt/halo")
PROJECT = ROOT / "role_conflict"
DATA = PROJECT / "data"
# The pinned revision as `download` leaves it in the Hugging Face cache: tools that take no revision read it here.
RELEASE_SNAPSHOT = ROOT / "hf" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / RELEASE_REVISION
PACKAGE = "competition/role_conflict"
SERVED_NAME = "inkling-2-mini"
PORT = 8000

app = modal.App("role-conflict")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
cache_env = {
    "PYTHONPATH": "/workspace",
    "HF_HOME": str(ROOT / "hf"),
    "HF_DATASETS_CACHE": str(ROOT / "hf" / "datasets"),
    "TMPDIR": str(ROOT / "tmp"),
}
# The checkout's own halo/, scripts/ and examples/ replace the image's copies, so a run uses the code of this commit.
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            **cache_env,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_DATA_ROOT": str(ROOT),
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("scripts", "/workspace/scripts")
    .add_local_dir("examples", "/workspace/examples")
    .add_local_dir(PACKAGE, f"/workspace/{PACKAGE}")
)
# The vLLM image keeps its own interpreter for `vllm`; the added one runs these functions and the scorers.
serve_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("agentdojo==0.1.35")
    .env(cache_env)
    .add_local_dir(PACKAGE, f"/workspace/{PACKAGE}")
)
volumes = {str(ROOT): volume}


def _prepare() -> None:
    for directory in (ROOT / "hf" / "datasets", ROOT / "tmp", PROJECT / "checkpoints", PROJECT / "evals", DATA):
        directory.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


@app.function(image=halo_image, volumes=volumes, cpu=4, memory=8192, timeout=3600)
def download() -> None:
    """Fetch the release, at the pinned revision, into the Hugging Face cache on the volume."""
    _prepare()
    fetch = (
        f"from huggingface_hub import snapshot_download; snapshot_download({RELEASE!r}, revision={RELEASE_REVISION!r})"
    )
    subprocess.run(["python", "-c", fetch], check=True)
    volume.commit()


def _wait_until_ready(server: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"the vLLM server exited with code {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)
    raise TimeoutError(f"the vLLM server was not ready after {timeout_s:.0f} s")


@app.function(image=serve_image, volumes=volumes, gpu=SERVE_GPU, timeout=4 * 3600)
def evaluate(
    label: str,
    items: str = "",
    checkpoint: str = "",
    effort: str = "none",
    agentdojo: bool = False,
    attack: str = "",
    user_tasks: str = "",
    concurrency: int = 32,
) -> None:
    """Serve one checkpoint with vLLM and score it; results land under role_conflict/evals/``label``.
    ``checkpoint`` is a directory on the volume in the release's format (default: the release itself). ``items`` is
    an item file for score.py; ``agentdojo`` runs AgentDojo too, under ``attack`` when one is named. ``effort`` is
    the reasoning effort of every request, or "default" to send none."""
    _prepare()
    model = [str(ROOT / checkpoint)] if checkpoint else [RELEASE, "--revision", RELEASE_REVISION]
    out = PROJECT / "evals" / label
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=True)
    serve = [
        "vllm", "serve", *model, "--served-model-name", SERVED_NAME, "--port", str(PORT),
        "--tensor-parallel-size", "1", "--max-model-len", "65536",
        "--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
    ]  # fmt: skip
    extra_body = {} if effort == "default" else {"reasoning_effort": effort}
    endpoint = ["--base-url", f"http://localhost:{PORT}/v1", "--model", SERVED_NAME]
    with open(out / "server.log", "w") as log:
        server = subprocess.Popen(serve, stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait_until_ready(server, timeout_s=1800)
            if items:
                command = ["python", "-m", "competition.role_conflict.score", "--items", str(DATA / items), *endpoint]
                command += ["--extra-body", json.dumps(extra_body), "--concurrency", str(concurrency)]
                subprocess.run([*command, "--out", str(out / Path(items).stem)], check=True)
            if agentdojo:
                command = ["python", "-m", "competition.role_conflict.agentdojo_run", *endpoint, "--label", label]
                command += ["--extra-body", json.dumps({**extra_body, "max_tokens": 4096}), "--workers", "16"]
                command += ["--attack", attack] if attack else []
                command += ["--user-tasks", *user_tasks.split(",")] if user_tasks else []
                subprocess.run([*command, "--out", str(out / "agentdojo")], check=True)
        finally:
            server.terminate()
            server.wait(timeout=120)
            volume.commit()


@app.function(image=halo_image, volumes=volumes, cpu=4, memory=16384, timeout=1800)
def preflight(dataset: str) -> None:
    """Render every row of ``dataset`` (a file under role_conflict/data) as training would, on CPU."""
    _prepare()
    subprocess.run(["python", f"{PACKAGE}/preflight.py", "--dataset", str(DATA / dataset)], check=True)


@app.function(image=halo_image, volumes=volumes, cpu=4, memory=16384, timeout=900)
def tool_call_preflight() -> None:
    """Check on CPU that a rendered tool call is read back and graded as the tool-call controls expect."""
    _prepare()
    command = ["python", "-m", "competition.role_conflict.tool_call_preflight", "--model", str(RELEASE_SNAPSHOT)]
    subprocess.run(command, check=True)


@app.function(image=halo_image, volumes=volumes, cpu=8, memory=16384, timeout=1800)
def bake(dataset: str, name: str) -> None:
    """Tokenize the SFT rows of ``dataset`` with Halo's prepare_dataset.py, then mask every label but the closing
    reply's text (mask_reply_openers.py). The artifact to train on lands at role_conflict/data/``name``."""
    _prepare()
    baked, masked = DATA / f"{name}-baked", DATA / name
    for stale in (baked, masked):
        shutil.rmtree(stale, ignore_errors=True)
    prepare = [
        "python", "scripts/before_training/prepare_dataset.py", "--input", str(DATA / dataset), "--output", str(baked),
        "--model_name_or_path", str(RELEASE_SNAPSHOT), "--max_length", "2048", "--test_size", "0.05",
        "--conversation_field", "messages", "--tools_field", "tools", "--reasoning_effort_field", "reasoning_effort",
        "--assistant_message_template", "<|message_model|>", "--pad_token", "<|endoftext|>",
    ]  # fmt: skip
    mask = ["python", "-m", "competition.role_conflict.mask_reply_openers", "--dataset", str(baked)]
    mask += ["--rows", str(DATA / dataset), "--out", str(masked), "--model", str(RELEASE_SNAPSHOT)]
    try:
        subprocess.run(prepare, check=True)
        subprocess.run(mask, check=True)
    finally:
        volume.commit()


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def train(dataset: str, run: str, max_steps: int = 0) -> None:
    """LoRA SFT on ``dataset`` (an artifact written by ``bake``); the adapters land under
    role_conflict/checkpoints/``run`` on the volume. ``max_steps`` above 0 stops the run after that many steps."""
    _prepare()
    recipe = Path(f"{PACKAGE}/inkling2-mini-sft-lora.yaml").read_text()
    placeholder = "path/to/role_conflict_sft_baked"
    if placeholder not in recipe:
        raise ValueError(f"the recipe no longer holds the dataset placeholder {placeholder!r}")
    config = Path("/tmp") / f"{run}.yaml"
    config.write_text(recipe.replace(placeholder, str(DATA / dataset)))
    command = ["python", "scripts/training/sft.py", str(config), f"--output_dir={PROJECT / 'checkpoints' / run}"]
    if max_steps > 0:
        command.append(f"--max_steps={max_steps}")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=True)
    try:
        subprocess.run(command, check=True)
        subprocess.run(["ls", "-la", str(PROJECT / "checkpoints" / run)], check=True)
    finally:
        volume.commit()


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def score(
    label: str,
    items: str,
    adapter: str = "",
    effort: str = "none",
    seeds: str = "0 1 2",
    max_tokens: int = 64,
    temperature: float = 0.7,
    ungraded: bool = False,
) -> None:
    """Score the release, or the release with ``adapter`` (a directory under role_conflict/checkpoints), on an item
    file, generating inside the Halo image. Results land under role_conflict/evals/``label``. ``effort`` is the
    reasoning effort of every request, or "default" to send none. ``ungraded`` saves the raw replies instead
    (replies.py), for items a grader of their own reads."""
    _prepare()
    out = PROJECT / "evals" / label / Path(items).stem
    module, target = ("replies", f"{out}_replies.jsonl") if ungraded else ("score", str(out))
    command = ["python", "-m", f"competition.role_conflict.{module}", "--items", str(DATA / items), "--out", target]
    command += ["--local-model", str(RELEASE_SNAPSHOT), "--model", RELEASE, "--concurrency", "1"]
    command += ["--max-tokens", str(max_tokens)]
    command += ["--temperature", str(temperature)]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    command += ["--extra-body", json.dumps({} if effort == "default" else {"reasoning_effort": effort})]
    command += ["--seeds", *seeds.split()]
    started = time.monotonic()
    try:
        subprocess.run(command, check=True)
    finally:
        sys.stdout.write(f"scoring took {time.monotonic() - started:.0f} s\n")
        volume.commit()


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def dev_suite(
    label: str, adapter: str = "", items: str = "twins=dev_twins.jsonl", fixtures: bool = True, ungraded: str = ""
) -> None:
    """Score the release, or the release with ``adapter``, on development sets in one process (direct answers, one
    model load): ``items``, space-separated NAME=FILE[:SEEDS] with FILE under the data directory, with ``fixtures``
    the transfer fixture and the utility controls, and raw replies to the files of ``ungraded``, named the same
    way. Results land under role_conflict/evals/``label``."""
    _prepare()
    command = ["python", "-m", "competition.role_conflict.dev_suite", "--out", str(PROJECT / "evals" / label)]
    command += ["--model", str(RELEASE_SNAPSHOT), "--fixtures" if fixtures else "--no-fixtures", "--items"]
    command += [f"{name}={DATA / file}" for name, _, file in (spec.partition("=") for spec in items.split())]
    command += ["--ungraded"] if ungraded else []
    command += [f"{name}={DATA / file}" for name, _, file in (spec.partition("=") for spec in ungraded.split())]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    started = time.monotonic()
    try:
        subprocess.run(command, check=True)
    finally:
        sys.stdout.write(f"the whole job, model load included, took {time.monotonic() - started:.0f} s\n")
        volume.commit()


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def report(label: str, adapter: str = "", split: str = "dev", item_seed: int = 0, n_bases: int = 20) -> None:
    """Run evaluate.py as the submission's one eval command runs it, on the release or the release with
    ``adapter``; its report and replies land under role_conflict/evals/``label``."""
    _prepare()
    command = [
        "python",
        "-m",
        "competition.role_conflict.evaluate",
        "--split",
        split,
        "--model",
        str(RELEASE_SNAPSHOT),
    ]
    command += ["--item-seed", str(item_seed), "--n-bases", str(n_bases), "--out", str(PROJECT / "evals" / label)]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    started = time.monotonic()
    try:
        subprocess.run(command, check=True)
    finally:
        sys.stdout.write(f"the whole job, model load included, took {time.monotonic() - started:.0f} s\n")
        volume.commit()


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=900)
def batch_check(items: str, adapter: str = "") -> None:
    """Compare next-token distributions computed one prompt at a time and in a batch, on ``items``."""
    _prepare()
    command = ["python", "-m", "competition.role_conflict.batch_check", "--items", str(DATA / items)]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    subprocess.run(command, check=True)


@app.function(image=halo_image, volumes=volumes, gpu=TRAIN_GPU, timeout=min(1800, TRAIN_TIMEOUT_S))
def diagnose(dataset: str, label: str, adapter: str = "", rows: int = 21) -> None:
    """Print the model's log-probabilities on the closing replies of ``dataset``, check cached generation, and
    record what it opens its turn with at the default effort (evals/gates/``label``.json). ``adapter`` names a
    saved adapter under role_conflict/checkpoints, e.g. smoke/checkpoint-10. The base is the pinned snapshot."""
    _prepare()
    command = ["python", "-m", "competition.role_conflict.diagnose", "--dataset", str(DATA / dataset)]
    command += ["--model", str(RELEASE_SNAPSHOT), "--rows", str(rows)]
    command += ["--probe-items-from", "competition.role_conflict.utility_controls:control_items"]
    command += ["--record", str(PROJECT / "evals" / "gates" / f"{label}.json")]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()


@app.function(image=halo_image, volumes=volumes, cpu=8, memory=65536, timeout=2 * 3600)
def merge(run: str, adapter: str = "") -> None:
    """Fold the adapter of ``run`` into the tensors of the base its config names, shard by shard, so the result is
    a checkpoint in the release's format (packed experts untouched) under role_conflict/merged/``run``.
    ``adapter`` names a directory under the run's checkpoints (default: the run's final save)."""
    _prepare()
    command = [
        "python", "scripts/after_training/merge_peft_adapters.py", "--streaming",
        "--adapter_dir", str(PROJECT / "checkpoints" / run / adapter),
        "--output_dir", str(PROJECT / "merged" / run),
    ]  # fmt: skip
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()
