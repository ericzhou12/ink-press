"""After publication, check the default Hub revisions and download both pinned datasets anonymously.

python -m competition.state_tracking.verify_public_data --train OWNER/TRAIN SHA --eval OWNER/EVAL SHA --writeup URL
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from . import stage_dataset, stage_eval_sets

HUB = "https://huggingface.co"


def verify_public_data(train: tuple[str, str], evaluation: tuple[str, str], writeup: str) -> dict:
    """Check the exact artifacts served to a reader following each unversioned dataset link."""
    for repo, commit in (train, evaluation):
        if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo) or not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError("Expected OWNER/REPO and a full lowercase Hub commit for each dataset")
    if train[0] == evaluation[0]:
        raise ValueError("Expected separate training and evaluation repositories")
    bundles = {
        train: stage_dataset.contents(writeup),
        evaluation: {name: data.encode() for name, data in stage_eval_sets.contents(writeup).items()},
    }
    from huggingface_hub import HfApi, constants, hf_hub_download  # noqa: PLC0415  optional outside the Halo image

    if constants.HF_HUB_OFFLINE:
        raise ValueError("Anonymous access cannot be verified offline")
    api = HfApi(endpoint=HUB, token=False)
    receipt = {}
    with tempfile.TemporaryDirectory() as cache:
        for (repo, commit), files in bundles.items():
            info = api.dataset_info(repo, timeout=30, files_metadata=True)
            if info.id != repo or info.sha != commit or info.private is not False or info.gated is not False:
                raise ValueError(f"{repo} must be public and ungated at the expected default revision")
            sizes = {f.rfilename: f.size for f in info.siblings or [] if f.rfilename != ".gitattributes"}
            if sizes != {name: len(data) for name, data in files.items()}:
                raise ValueError(f"Unexpected files or sizes in {repo}")
            hashes = {}
            for name, expected in files.items():
                path = hf_hub_download(
                    repo_id=repo,
                    repo_type="dataset",
                    revision=commit,
                    filename=name,
                    endpoint=HUB,
                    token=False,
                    force_download=True,
                    cache_dir=cache,
                )
                data = Path(path).read_bytes()
                if data != expected:
                    raise ValueError(f"Published file differs from the local release: {repo}/{name}")
                hashes[name] = hashlib.sha256(data).hexdigest()
            receipt[repo] = {"revision": commit, "sha256": hashes}
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs=2, required=True, metavar=("REPO", "COMMIT"))
    parser.add_argument("--eval", nargs=2, required=True, metavar=("REPO", "COMMIT"))
    parser.add_argument("--writeup", required=True, help="public article URL printed on both cards")
    args = parser.parse_args()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    result = verify_public_data(tuple(args.train), tuple(args.eval), args.writeup)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
