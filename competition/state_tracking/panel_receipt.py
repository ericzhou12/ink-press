"""Seal an ungraded panel locally. Default output is a digest-only JSON receipt.

python -BS -m competition.state_tracking.panel_receipt PANEL ARCHIVE SOURCE_REVISION [--grader NEW_DIRECTORY]
Use --verify-grader DIRECTORY instead to verify a staged copy against the original archive.
For a stopped, incomplete paired job --incomplete produces only hashes and prefix counts.
Only final answer fields are exported for a completed job. Treat all text as untrusted, including any generated
links. A pattern match calls for private review. Never change or drop answers to clear a flag.
No network, grader or key is used.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from . import gym_seed_worker
from . import panel_worker as worker
from .redact_sessions import COMPILED

PANELS = {p.label: p for p in (worker.IFEVAL, worker.XRD, worker.TWO_SOURCES)}
FIELDS = ("item_id", "seed", "response", "finish_reason", "completion_tokens", "prompt_tokens", "error")


def inventory(root):
    """Use only fixed local filenames. Reject links and extra files even if the receipt omits them."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid archive root")
    files = (*worker.FILES, "finished.sha256")
    if {p.name for p in root.iterdir()} != {path.split("/")[0] for path in files}:
        raise ValueError("Unexpected panel inventory")
    for arm in worker.ARMS:
        folder = root / arm
        if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != {"replies.jsonl"}:
            raise ValueError("Unexpected arm inventory")
    if any((root / name).is_symlink() or not (root / name).is_file() for name in files):
        raise ValueError("Unexpected archive file type")
    return {name: worker.sha256(root / name) for name in files}


def incomplete(panel, root, revision):
    """Record an ungraded interruption. The caller must separately confirm the app has stopped."""
    allowed = {*worker.FILES[:-1], "failed.json", "failed.sha256"}
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid archive root")
    paths = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError("Linked archive entry")
        if name in worker.ARMS and path.is_dir():
            continue
        if name not in allowed or not path.is_file():
            raise ValueError("Unexpected file or completion marker")
        paths[name] = path.read_bytes()
    if not {"job.json", "inputs.jsonl"} <= paths.keys():
        raise ValueError("Missing job or inputs")
    ids = worker.requests(panel, paths["inputs.jsonl"])
    job = json.loads(paths["job.json"], object_pairs_hook=worker.gym.unique_object)
    if job != worker.job(panel, revision):
        raise ValueError("Run differs from registration")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in paths.items()}
    stamped = "failed.sha256" in paths
    if stamped:
        files = [name for name in (*worker.FILES, "failed.json") if name in paths]
        expected = "".join(f"{hashes[name]}  {name}\n" for name in files)
        if "failed.json" not in paths or expected.encode() != paths["failed.sha256"]:
            raise ValueError("Failure checksum mismatch")
    counts, tails = {}, {}
    for arm in worker.ARMS:
        data = paths.get(f"{arm}/replies.jsonl", b"")
        *lines, tail = data.split(b"\n")
        # A torn last line is hashed in place, never parsed, repaired or counted.
        if len(lines) > panel.count:
            raise ValueError("Too many records")
        for key, line in zip(ids[: len(lines)], lines, strict=True):
            row = json.loads(line, object_pairs_hook=worker.gym.unique_object)
            if row["item_id"] != key or type(row["seed"]) is not int or row["seed"] != 0:
                raise ValueError("Unexpected prefix or seed")
        counts[arm], tails[arm] = len(lines), len(tail)
    if (counts["grpo"] or tails["grpo"]) and (counts["release"] != panel.count or tails["release"]):
        raise ValueError("Second arm before a complete first arm")
    return {
        "panel": panel.label,
        "revision": revision,
        "status": "ungraded",
        "worker_failure_checksums_verified": stamped,
        "retrieval_sha256": hashes,
        "ordered_records": counts,
        "unterminated_bytes": tails,
    }


def project(path):
    """Restrict output to the fields needed by the blinded grader. Preserve malformed status."""
    lines = []
    times = []
    for line in path.read_bytes().splitlines():
        row = json.loads(line, object_pairs_hook=worker.gym.unique_object)
        if row.get("tool_calls"):
            raise ValueError("Unexpected tool output requires review")
        if row.get("malformed") is not None and not isinstance(row["malformed"], str):
            raise ValueError("Unexpected parser status")
        keep = {name: row[name] for name in FIELDS}
        keep["malformed"] = bool(row.get("malformed"))
        lines.append(json.dumps(keep, sort_keys=True, allow_nan=False) + "\n")
        times.append(row["seconds"])
    return "".join(lines).encode(), math.fsum(times)


REVIEW = COMPILED + (
    ("private link", re.compile(r"(?i)https?://[^\s]+[?&#](?:access_token|signature|token|key|api_key|sig)=")),
    ("private path", re.compile(r"/(?:Users|home)/[^/\s]+/|/private/var/folders/")),
    ("internal marker", re.compile(r"(?i)<(?:/?think|/?analysis|\|channel\|analysis|/?tool_call)>")),
    ("key header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


def inspect(projected):
    """Return locations only. A detector miss is not a privacy guarantee."""
    issues = []
    for name, blob in projected.items():
        for line_number, line in enumerate(blob.splitlines(), 1):
            text = json.loads(line)["response"] or ""
            for category, pattern in REVIEW:
                if pattern.search(text):
                    issues.append({"file": name, "line": line_number, "category": category})
    return issues


def verify_copy(folder, projected):
    if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != set(projected):
        raise ValueError("Unexpected grader export inventory")
    for name, data in projected.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError("Grader export differs from the verified projection")


def finish(result, root, projected, grader, verify):
    result["grader_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in projected.items()}
    result["review_flags"] = inspect(projected)
    if grader is not None:
        target = grader.resolve()
        if target.is_relative_to(Path(__file__).resolve().parents[2]) or target.is_relative_to(root.resolve()):
            raise ValueError("Use a new directory outside the checkout and archive")
        target.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, blob in projected.items():
            with (target / name).open("xb") as stream:
                stream.write(blob)
        verify_copy(target, projected)
    if verify is not None:
        verify_copy(verify, projected)
    return result


def seal_seed3(root, revision, grader=None, verify=None):
    """Use the registered single-arm audit and export the same final fields as the paired panels."""
    result = gym_seed_worker.audit(root, revision)
    data, seconds = project(root / gym_seed_worker.REPLIES)
    if seconds > result["elapsed_seconds"] or result != gym_seed_worker.audit(root, revision):
        raise ValueError("Seed 3 archive or timing mismatch")
    result["panel"] = gym_seed_worker.LABEL
    return finish(result, root, {"seed3.jsonl": data}, grader, verify)


def seal(panel, root, revision, grader=None, verify=None):
    raw = inventory(root)
    result = worker.audit(panel, root, revision)
    projected = {}
    seconds = []
    for i, arm in enumerate(worker.ARMS):
        data, elapsed = project(root / arm / "replies.jsonl")
        if panel.arm_seconds and elapsed > panel.arm_seconds[i]:
            raise ValueError("Request times exceed arm allowance")
        seconds.append(elapsed)
        projected[arm + ".jsonl"] = data
    if math.fsum(seconds) > result["elapsed_seconds"]:
        raise ValueError("Sequential request times exceed worker duration")
    if raw != inventory(root):
        raise ValueError("Archive changed during verification")
    result.update(panel=panel.label, raw_sha256=raw)
    return finish(result, root, projected, grader, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=[*PANELS, gym_seed_worker.LABEL])
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--grader", type=Path)
    target.add_argument("--verify-grader", type=Path)
    target.add_argument("--incomplete", action="store_true")
    args = parser.parse_args()
    options = (args.archive, args.revision, args.grader, args.verify_grader)
    if args.incomplete:
        if args.panel not in PANELS:
            parser.error("--incomplete applies only to the paired panels")
        record = incomplete(PANELS[args.panel], args.archive, args.revision)
    else:
        record = seal_seed3(*options) if args.panel == gym_seed_worker.LABEL else seal(PANELS[args.panel], *options)
    sys.stdout.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
