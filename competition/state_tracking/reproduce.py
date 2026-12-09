"""Run the paired development evaluation from the submission checkout in the Halo image.

python -m competition.state_tracking.reproduce OWNER/REPO ADAPTER_COMMIT [--out NEW_DIR]
The default is 60 questions at three seeds per model. --smoke checks six known questions at one seed.
--check-public only verifies the adapter anonymously in a new cache, without loading either model.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import rehearsal_audit as rehearsal
from .evaluate import ADAPTER_CONFIG, ADAPTER_WEIGHTS, release_of_recipe
from .paired_readout import SEEDS, index_rows
from .readout import load
from .stage_adapter import release_documents

FULL_ROSTER = "90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf"
HUB = "https://huggingface.co"


def stage(
    repo: str,
    commit: str,
    folder: Path,
    *,
    public_cache: Path | None = None,
    documents: dict[str, bytes] | None = None,
) -> dict:
    """Copy only the pinned inference files. Optionally check the complete release against the staged documents."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  only needed in the Halo image

    options = {}
    if public_cache is not None:
        from huggingface_hub import HfApi, constants  # noqa: PLC0415

        if constants.HF_HUB_OFFLINE:
            raise ValueError("Public visibility cannot be verified offline")
        public_cache.mkdir()
        # For the final card check, the unversioned link must lead to the pinned contents.
        info = HfApi(endpoint=HUB, token=False).model_info(
            repo, revision=commit if documents is None else None, timeout=30
        )
        if info.id != repo or info.sha != commit or info.private is not False or info.gated is not False:
            raise ValueError("Expected the requested public, ungated model and exact revision")
        if documents is not None:
            # A filtered download alone would hide an accidentally published training checkpoint.
            expected = (rehearsal.ADAPTER | rehearsal.PROCESSOR).keys() | documents.keys()
            names = {file.rfilename for file in info.siblings or []}
            if names - {".gitattributes"} != expected:
                raise ValueError("Unexpected or missing files in the published adapter repository")
        options = {"endpoint": HUB, "force_download": True, "cache_dir": public_cache}
    if documents is not None:
        if public_cache is None:
            raise ValueError("The document check requires a fresh public cache")
        for name, data in documents.items():
            source = hf_hub_download(repo_id=repo, revision=commit, filename=name, token=False, **options)
            if Path(source).read_bytes() != data:
                raise ValueError(f"The public model card or license differs from the staged release: {name}")
    folder.mkdir()
    for name in rehearsal.ADAPTER | rehearsal.PROCESSOR:
        source = hf_hub_download(repo_id=repo, revision=commit, filename=name, token=False, **options)
        shutil.copyfile(source, folder / name)
    return rehearsal.check_adapter(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", help="public adapter on Hugging Face, OWNER/REPO")
    parser.add_argument("commit", help="full 40-character adapter commit")
    parser.add_argument(
        "--out", type=Path, help="new directory outside this checkout, default a fresh temporary directory"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="rehearse only, six questions at seed zero")
    modes.add_argument("--check-public", action="store_true", help="verify anonymous access to the adapter only")
    parser.add_argument(
        "--writeup", help="with --check-public, also verify the default revision, model card and license"
    )
    args = parser.parse_args()
    if args.writeup is not None and not args.check_public:
        parser.error("--writeup requires --check-public")
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", args.repo) or not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("expected OWNER/REPO and a full lowercase Hub commit")
    model, revision = release_of_recipe()
    if Path(model).is_dir():
        parser.error(f"a local directory shadows the pinned base model {model}")
    started = time.monotonic()
    parent = Path(__file__).resolve().parents[2]
    path = args.out if args.out else Path(tempfile.gettempdir())
    if path.resolve().is_relative_to(parent):
        parser.error("choose an output location outside the checkout")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        root = args.out.resolve()
    else:
        root = Path(tempfile.mkdtemp(prefix="inkling-dev-")).resolve()
    mode = "check-public" if args.check_public else "smoke" if args.smoke else "full"
    sys.stdout.write(f"{mode} output in {root}\n")
    sys.stdout.flush()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    folder = root / "checkpoint"
    if args.check_public:
        documents = release_documents(args.writeup) if args.writeup is not None else None
        hashes = stage(args.repo, args.commit, folder, public_cache=root / "hub", documents=documents)
        evidence = {"endpoint": HUB, "adapter": args.repo, "adapter_revision": args.commit, "sha256": hashes}
        if documents is not None:
            evidence["default_revision"] = args.commit
            evidence["model_card_sha256"] = hashlib.sha256(documents["README.md"]).hexdigest()
            evidence["license_sha256"] = hashlib.sha256(documents["LICENSE"]).hexdigest()
        receipt = json.dumps(evidence, indent=2) + "\n"
        (root / "public.json").write_text(receipt)
        sys.stdout.write(receipt)
        return
    hashes = stage(args.repo, args.commit, folder)
    seeds = [0] if args.smoke else SEEDS
    roster = rehearsal.ROSTER if args.smoke else FULL_ROSTER
    inputs = {
        "mode": mode,
        "base": model,
        "base_revision": revision,
        "adapter": args.repo,
        "adapter_revision": args.commit,
        "sha256": hashes,
        "roster_sha256": roster,
        "seeds": seeds,
    }
    (root / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    scores = {}
    # Each process releases its GPU memory before the next model loads.
    for arm in ("release", "adapter"):
        out = root / arm
        command = [
            sys.executable,
            "-m",
            "competition.state_tracking.evaluate",
            "--out",
            str(out),
            "--model",
            model,
            "--model-revision",
            revision,
            "--split",
            "dev",
            "--n-sets",
            "1" if args.smoke else "10",
            "--seeds",
            *map(str, seeds),
            "--expect-sha256",
            roster,
        ]
        if arm == "adapter":
            command += [
                "--adapter",
                str(folder),
                "--expect-adapter-sha256",
                hashes[ADAPTER_WEIGHTS],
                "--expect-adapter-config-sha256",
                hashes[ADAPTER_CONFIG],
            ]
        subprocess.run(command, check=True)
        index_rows(load(out / "items.jsonl"), load(out / "replies.jsonl"), seeds=seeds)
        report = json.loads((out / "report.json").read_text())
        scores[arm] = report["mean_credit"]
    comparison = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "competition.state_tracking.compare",
            "--first",
            str(root / "release"),
            "--second",
            str(root / "adapter"),
        ]
    )
    paired = json.loads(comparison)
    if paired["both_graded"] != (6 if args.smoke else 180):
        raise ValueError("Incomplete paired evaluation")
    if args.smoke:
        (root / "audit.json").write_text(json.dumps(rehearsal.audit(root), indent=2) + "\n")
    (root / "compare.json").write_bytes(comparison)
    result = {"mode": mode, "mean_credit": scores, "paired": paired, "elapsed_seconds": time.monotonic() - started}
    summary = json.dumps(result, indent=2) + "\n"
    (root / "finished.json").write_text(summary)
    sys.stdout.write(summary)


if __name__ == "__main__":
    main()
