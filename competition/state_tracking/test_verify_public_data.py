"""Check the pinned Hub client against synthetic HTTP responses, without a live account."""

import hashlib

import pytest

from . import stage_dataset, stage_eval_sets
from .verify_public_data import verify_public_data

TRAIN = ("example/train", "a" * 40)
EVAL = ("example/questions", "b" * 40)
ARTICLE = "https://huggingface.co/spaces/example/article"


@pytest.mark.parametrize("other", [TRAIN, ("example/eval", "main"), ("../bad", EVAL[1])])
def test_invalid_identity_fails_before_network(other):
    with pytest.raises(ValueError, match="separate|OWNER"):
        verify_public_data(TRAIN, other, ARTICLE)


@pytest.mark.parametrize("problem", [None, "private", "gated", "moved", "extra", "card", "row"])
def test_anonymous_dataset_downloads(monkeypatch, problem):
    httpx = pytest.importorskip("httpx")
    hub = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(hub, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("HF_TOKEN", "synthetic-credential-must-stay-local")
    bundles = {
        TRAIN: stage_dataset.contents(ARTICLE),
        EVAL: {k: v.encode() for k, v in stage_eval_sets.contents(ARTICLE).items()},
    }
    downloads = []

    def send(client, request, **kwargs):
        assert request.url.host == "huggingface.co" and "authorization" not in request.headers
        for (repo, sha), files in bundles.items():
            if request.url.path == f"/api/datasets/{repo}":
                names = [{"rfilename": k, "size": len(v)} for k, v in files.items()]
                names.append({"rfilename": ".gitattributes", "size": 90})
                info = {"id": repo, "sha": sha, "gated": False, "private": False, "siblings": names}
                if repo == EVAL[0]:
                    if problem in ("private", "gated"):
                        info[problem] = True
                    if problem == "moved":
                        info["sha"] = "c" * 40
                    if problem == "extra":
                        names.append({"rfilename": "train.jsonl", "size": 1})
                return httpx.Response(200, json=info, request=request)
            prefix = f"/datasets/{repo}/resolve/{sha}/"
            if request.url.path.startswith(prefix):
                name = request.url.path.removeprefix(prefix)
                data = files[name]
                if repo == EVAL[0] and (problem, name) in {("card", "README.md"), ("row", "heldout.jsonl")}:
                    data = b"!" + data[1:]
                headers = {
                    "X-Repo-Commit": sha,
                    "ETag": hashlib.sha256(data).hexdigest(),
                    "Content-Length": str(len(data)),
                }
                if request.method == "GET":
                    downloads.append((repo, name))
                return httpx.Response(
                    200, headers=headers, content=data if request.method == "GET" else b"", request=request
                )
        raise AssertionError("Unexpected Hub request")

    monkeypatch.setattr(httpx.Client, "send", send)
    if problem:
        with pytest.raises(ValueError, match="ungated|Unexpected files|differs"):
            verify_public_data(TRAIN, EVAL, ARTICLE)
        return
    assert verify_public_data(TRAIN, EVAL, ARTICLE) == {
        repo: {"revision": sha, "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
        for (repo, sha), files in bundles.items()
    }
    assert sorted(downloads) == sorted((repo, name) for (repo, _), files in bundles.items() for name in files)
