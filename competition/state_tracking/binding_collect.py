"""Collect the pinned synthetic binding probe, with no private model records or answer keys in requests."""

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .binding_probe import rows
from .weight_roster import encode

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
SHA = "81a2f9b16ec10feac40d336086389d76d09f7791c0fcfd2dee53bc6b94a6dd30"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect")


def requests():
    cases = rows()
    if len(cases) != 56 or hashlib.sha256(encode(cases)).hexdigest() != SHA:
        raise ValueError("Wrong calibration roster")
    batch = []
    for case in cases:
        payload = {"model": MODEL, "messages": case["messages"], "temperature": 0, "max_tokens": 64, "n": 1}
        data = json.dumps(payload).encode()
        if len(data) > 1024:
            raise ValueError("Unexpected request length")
        batch.append((case["item_id"], data))
    return batch


def collect(directory, key, opener):
    batch = requests()
    if not key:
        raise ValueError("Missing API key")
    directory.mkdir(exist_ok=False, parents=True)
    with (directory / "replies.jsonl").open("x") as stream:
        for uid, payload in batch:
            req = urllib.request.Request(
                URL,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + key,
                },
            )
            try:
                with opener.open(req, timeout=40) as response:
                    raw = json.load(response)
                (choice,) = raw["choices"]
                usage = raw["usage"]
                counts = [usage["prompt_tokens"], usage["completion_tokens"]]
                if raw["model"] != MODEL or any(type(v) is not int or v < 0 for v in counts):
                    raise ValueError("Unexpected model or billing data")
                if not 0 < counts[0] <= 2048 or counts[1] > 64:
                    raise ValueError("Outside metering envelope")
                content = choice["message"]["content"]
                if not isinstance(content, str) or key in content or len(content) > 4096:
                    raise ValueError("Invalid output")
                row = {
                    "item_id": uid,
                    "response": content,
                    "finish_reason": choice["finish_reason"],
                    "model": MODEL,
                    "prompt_tokens": counts[0],
                    "completion_tokens": counts[1],
                    "error": None,
                }
            except Exception as exc:
                row = {"item_id": uid, "response": None, "finish_reason": None, "error": type(exc).__name__}
                if isinstance(exc, urllib.error.HTTPError):
                    row["status"] = exc.code
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if row["error"]:
                raise RuntimeError("Incomplete collection. First error recorded without retry.")
            time.sleep(1.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    collect(args.new_directory, os.environ.get("NEBIUS_API_KEY"), urllib.request.build_opener(NoRedirect()))
