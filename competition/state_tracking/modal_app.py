"""Modal entry points for the state-tracking study: check and build a training dataset, train, score a model.

From the root of the checkout, after `modal setup` and role_conflict's `download`:

  modal volume put halo-runs grpo_rows.jsonl /state_tracking/data/grpo_rows.jsonl
  modal volume put halo-runs grpo_rows.jsonl.validation /state_tracking/data/grpo_rows.jsonl.validation
  modal run competition/state_tracking/modal_app.py::dataset --rows grpo_rows.jsonl --name grpo
  modal run competition/state_tracking/modal_app.py::train --dataset grpo --run smoke --max-steps 10
  modal run competition/state_tracking/modal_app.py::evaluate --label release-dev
  modal run competition/state_tracking/modal_app.py::evaluate_pair --label pair-dev --adapter RUN/CHECKPOINT
  modal run competition/state_tracking/modal_app.py::retrain --run smoke --overrides "--max_steps=10"

Row files are read from state_tracking/data on the volume and every result lands under state_tracking/ there.
"""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

from competition.role_conflict.modal_app import (
    RELEASE_SNAPSHOT,
    ROOT,
    TRAIN_GPU,
    TRAIN_TIMEOUT_S,
    halo_image,
    volume,
    volumes,
)

PACKAGE = "competition/state_tracking"
PROJECT = ROOT / "state_tracking"
DATA = PROJECT / "data"
# kind of training -> (Halo script, recipe in this package, dataset placeholder in the recipe, preflight caps)
RECIPES = {
    "grpo": (
        "scripts/training/grpo/offline.py",
        "inkling2-mini-offline-grpo-lora.yaml",
        "path/to/grpo_rows",
        ("--max-prompt-length", "512", "--max-completion-length", "1536"),
    ),
    "sft": (
        "scripts/training/sft.py",
        "inkling2-mini-sft-lora.yaml",
        "path/to/state_tracking_sft_baked",
        ("--max-prompt-length", "2048", "--max-completion-length", "1536"),
    ),
}
# Supervised rows whose reply is an answer with no reasoning: the same script and recipe, other labels.
RECIPES["sft_direct"] = RECIPES["sft"]

app = modal.App("state-tracking")
image = halo_image.add_local_dir(PACKAGE, f"/workspace/{PACKAGE}")


def _prepare() -> None:
    for directory in (DATA, PROJECT / "checkpoints", PROJECT / "evals", PROJECT / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


def _peak_gpu_memory_mib(stop: threading.Event, readings: list[int]) -> None:
    """Append the GPU's used memory to ``readings`` every five seconds until ``stop`` is set."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    while not stop.wait(5):
        readings.append(int(subprocess.run(query, check=True, capture_output=True, text=True).stdout.split()[0]))


def _moved_adapter_tensors(checkpoint: Path) -> tuple[int, int]:
    """How many of the adapter's LoRA B matrices under ``checkpoint`` are no longer all zero, and how many there
    are. They start at zero, so one that moved shows the optimizer reached the adapter."""
    from safetensors.torch import load_file  # noqa: PLC0415  torch exists only in the Halo image

    tensors = load_file(str(checkpoint / "adapter_model.safetensors"))
    b_matrices = [tensor for name, tensor in tensors.items() if "lora_B" in name]
    return sum(bool(tensor.abs().sum() > 0) for tensor in b_matrices), len(b_matrices)


@app.function(image=image, volumes=volumes, cpu=8, memory=16384, timeout=1800)
def dataset(rows: str, name: str, kind: str = "grpo") -> None:
    """Check the rows of ``rows`` and of ``rows``.validation (files under state_tracking/data, written by pool.py)
    as training would render them, refuse any the recipe's caps would cut, and save both as one dataset with its
    own split at state_tracking/data/``name``. With ``kind`` sft the dataset is then tokenized by Halo's
    prepare_dataset.py and relabeled by reply_labels.py, so that a row trains its reasoning as well as its answer.
    With ``kind`` sft_direct the rows hold answers with no reasoning, and the first project's
    mask_reply_openers.py leaves each row training its answer's text alone."""
    _prepare()
    _, _, _, caps = RECIPES[kind]
    train_file, validation_file = DATA / rows, DATA / f"{rows}.validation"
    for path in (train_file, validation_file):
        check = ["python", "competition/role_conflict/preflight.py", "--dataset", str(path)]
        subprocess.run([*check, "--model", str(RELEASE_SNAPSHOT), *caps], check=True)
    split = DATA / name if kind == "grpo" else PROJECT / "tmp" / f"{name}-split"
    baked = PROJECT / "tmp" / f"{name}-baked"
    for stale in (split, baked, DATA / name):
        shutil.rmtree(stale, ignore_errors=True)
    build = (
        "import datasets as d, sys; "
        "d.DatasetDict(train=d.Dataset.from_json(sys.argv[1]), test=d.Dataset.from_json(sys.argv[2]))"
        ".save_to_disk(sys.argv[3])"
    )
    try:
        subprocess.run(["python", "-c", build, str(train_file), str(validation_file), str(split)], check=True)
        if kind != "grpo":
            prepare = ["python", "scripts/before_training/prepare_dataset.py", "--input", str(split)]
            prepare += ["--output", str(baked), "--model_name_or_path", str(RELEASE_SNAPSHOT)]
            prepare += ["--max_length", "2048", "--conversation_field", "messages"]
            prepare += ["--reasoning_effort_field", "reasoning_effort"]
            prepare += ["--assistant_message_template", "<|message_model|>", "--pad_token", "<|endoftext|>"]
            subprocess.run(prepare, check=True)
        if kind == "sft":
            relabel = ["python", "-m", "competition.state_tracking.reply_labels", "--dataset", str(baked)]
            subprocess.run([*relabel, "--out", str(DATA / name), "--model", str(RELEASE_SNAPSHOT)], check=True)
        if kind == "sft_direct":
            # An answer with no reasoning trains its text alone, so the opener the rollout forced stays untrained.
            every_row = PROJECT / "tmp" / f"{name}-rows.jsonl"
            every_row.write_text(train_file.read_text() + validation_file.read_text())
            mask = ["python", "-m", "competition.role_conflict.mask_reply_openers", "--dataset", str(baked)]
            mask += ["--rows", str(every_row), "--out", str(DATA / name), "--model", str(RELEASE_SNAPSHOT)]
            subprocess.run(mask, check=True)
    finally:
        volume.commit()


@app.function(image=image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def train(dataset: str, run: str, kind: str = "grpo", max_steps: int = 0, overrides: str = "") -> None:
    """Train one LoRA adapter on ``dataset`` (written by ``dataset``) with the recipe of ``kind``, grpo or sft;
    it lands under state_tracking/checkpoints/``run``. ``max_steps`` above 0 makes it a smoke test: the run stops
    there, saves that step, and fails unless some LoRA B matrix has left zero. ``overrides`` are further
    --key=value flags for the Halo script, space-separated, each printed with the command."""
    _prepare()
    script, recipe_name, placeholder, _ = RECIPES[kind]
    recipe = Path(f"{PACKAGE}/{recipe_name}").read_text()
    if placeholder not in recipe:
        raise ValueError(f"the recipe no longer holds the dataset placeholder {placeholder!r}")
    config = Path("/tmp") / f"{run}.yaml"
    config.write_text(recipe.replace(placeholder, str(DATA / dataset)))
    out = PROJECT / "checkpoints" / run
    command = ["python", script, str(config), f"--output_dir={out}", "--report_to=none"]
    if max_steps > 0:
        command += [f"--max_steps={max_steps}", "--save_strategy=steps", f"--save_steps={max_steps}"]
    command += overrides.split()
    sys.stdout.write(f"command: {' '.join(command)}\n")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=True)
    started = time.monotonic()
    stop, readings = threading.Event(), []
    sampler = threading.Thread(target=_peak_gpu_memory_mib, args=(stop, readings), daemon=True)
    sampler.start()
    try:
        subprocess.run(command, check=True)
        sys.stdout.write(f"training took {time.monotonic() - started:.0f} s, model load included\n")
        stop.set()
        sampler.join()
        sys.stdout.write(f"largest of {len(readings)} GPU memory readings 5 s apart: {max(readings, default=0)} MiB\n")
        if max_steps > 0:
            moved, total = _moved_adapter_tensors(out / f"checkpoint-{max_steps}")
            sys.stdout.write(f"{moved} of {total} LoRA B matrices moved from zero\n")
            if not moved:
                raise RuntimeError("no LoRA B matrix moved: the optimizer did not reach the adapter")
    finally:
        stop.set()
        volume.commit()


@app.function(image=image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def retrain(run: str, overrides: str = "") -> None:
    """Run train.sh as a clean checkout would, from the pool saved in the repository and with the model fetched
    by its name; the rows, dataset and adapter land under state_tracking/retrain/``run``. ``overrides`` are
    --key=value flags for the Halo script, space-separated."""
    _prepare()
    started = time.monotonic()
    try:
        subprocess.run(["bash", f"{PACKAGE}/train.sh", str(PROJECT / "retrain" / run), *overrides.split()], check=True)
    finally:
        sys.stdout.write(f"the whole job, model fetch included, took {time.monotonic() - started:.0f} s\n")
        volume.commit()


def _evaluate_command(
    out: Path,
    split: str,
    item_seed: int,
    n_sets: int,
    seeds: str,
    adapter: str = "",
    expect_sha256: str = "",
    expect_adapter_sha256: str = "",
    expect_adapter_config_sha256: str = "",
) -> list[str]:
    """The eval command for the release, or the release with ``adapter`` (a directory under
    state_tracking/checkpoints), writing into ``out``."""
    command = ["python", "-m", "competition.state_tracking.evaluate", "--split", split]
    command += ["--model", str(RELEASE_SNAPSHOT), "--out", str(out)]
    command += ["--item-seed", str(item_seed), "--n-sets", str(n_sets), "--seeds", *seeds.split()]
    command += ["--adapter", str(PROJECT / "checkpoints" / adapter)] if adapter else []
    command += ["--expect-sha256", expect_sha256] if expect_sha256 else []
    command += ["--expect-adapter-sha256", expect_adapter_sha256] if expect_adapter_sha256 else []
    command += ["--expect-adapter-config-sha256", expect_adapter_config_sha256] if expect_adapter_config_sha256 else []
    return command


@app.function(image=image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def evaluate(
    label: str,
    adapter: str = "",
    split: str = "dev",
    item_seed: int = 0,
    n_sets: int = 10,
    seeds: str = "0 1 2",
    draft_sentence: bool = False,
    expect_sha256: str = "",
    effort: str = "",
    length: int = 0,
    n_bins: int = 0,
    expect_adapter_sha256: str = "",
    expect_adapter_config_sha256: str = "",
) -> None:
    """Run evaluate.py as the one eval command runs it, on the release or the release with ``adapter`` (a
    directory under state_tracking/checkpoints); its items, replies and report land under
    state_tracking/evals/``label``."""
    _prepare()
    command = _evaluate_command(
        PROJECT / "evals" / label,
        split,
        item_seed,
        n_sets,
        seeds,
        adapter,
        expect_sha256,
        expect_adapter_sha256,
        expect_adapter_config_sha256,
    )
    command += ["--draft-sentence"] if draft_sentence else []
    command += ["--effort", effort] if effort else []
    command += ["--length", str(length)] if length else []
    command += ["--n-bins", str(n_bins)] if n_bins else []
    started = time.monotonic()
    try:
        subprocess.run(command, check=True)
    finally:
        sys.stdout.write(f"the whole job, model load included, took {time.monotonic() - started:.0f} s\n")
        volume.commit()


@app.function(image=image, volumes=volumes, gpu=TRAIN_GPU, timeout=TRAIN_TIMEOUT_S)
def evaluate_pair(
    label: str,
    adapter: str,
    split: str = "dev",
    item_seed: int = 0,
    n_sets: int = 10,
    seeds: str = "0 1 2",
    expect_sha256: str = "",
    expect_adapter_sha256: str = "",
    expect_adapter_config_sha256: str = "",
) -> None:
    """Score the release and then the release with ``adapter`` in one job on one GPU, as the manifest asks of a
    reported result, and compare them. The two runs of evaluate.py land under
    state_tracking/evals/``label``/release and /adapter, with compare.py's report beside them as compare.json.
    The volume is committed after each step, so a job that stops early keeps what it finished."""
    _prepare()
    out = PROJECT / "evals" / label
    shared = (split, item_seed, n_sets, seeds)
    started = time.monotonic()
    try:
        subprocess.run(_evaluate_command(out / "release", *shared, expect_sha256=expect_sha256), check=True)
        volume.commit()
        subprocess.run(
            _evaluate_command(
                out / "adapter", *shared, adapter, expect_sha256, expect_adapter_sha256, expect_adapter_config_sha256
            ),
            check=True,
        )
        volume.commit()
        compare = ["python", "-m", "competition.state_tracking.compare"]
        compare += ["--first", str(out / "release"), "--second", str(out / "adapter")]
        (out / "compare.json").write_text(subprocess.run(compare, check=True, capture_output=True, text=True).stdout)
    finally:
        sys.stdout.write(f"the whole job, both models and their loads, took {time.monotonic() - started:.0f} s\n")
        volume.commit()
