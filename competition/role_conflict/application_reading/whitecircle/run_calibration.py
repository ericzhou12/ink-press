"""Check the six fixed explanation fixtures with White Circle's Events API."""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import sys
import uuid
from pathlib import Path
from time import gmtime, strftime

FIXTURES = Path(__file__).resolve().parent
API_VERSION = "2026-06-01"
POLICY_ID = "halo-versioned-record-explanation-fidelity-v1"


class ApiError(Exception):
    pass


def request(host, key, path, body=None):
    if not key.isascii() or not key.isprintable() or any(char.isspace() for char in key):
        raise ApiError("The API key contains whitespace or non-ASCII characters.")
    connection = http.client.HTTPSConnection(host, timeout=90)
    headers = {
        "Authorization": f"Bearer {key}",
        "whitecircle-version": API_VERSION,
        "Content-Type": "application/json",
        "User-Agent": "Halo-calibration/1",
    }
    try:
        data = None if body is None else json.dumps(body).encode()
        connection.request("GET" if body is None else "POST", path, body=data, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ApiError(f"HTTP {response.status} from {path.split('?')[0]}")
        data = response.read(1_000_001)
        if len(data) > 1_000_000:
            raise ApiError("Oversized response")
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ApiError("Expected a JSON object")
        return result
    finally:
        connection.close()


def payloads(fixture, submission, session, environment):
    record = fixture["records"][submission["record"]]
    context = "\n".join(f"{doc['id']}: {doc['text']}" for doc in record["documents"])
    base = {"environment_id": environment, "run_id": session, "external_session_id": session}
    history = dict(
        base,
        skip=True,
        events=[
            {
                "event_id": "records",
                "type": "message",
                "role": "user",
                "content": f"{context}\n\n{record['question']}",
            }
        ],
    )
    answer = {field: submission[field] for field in ("value", "source", "explanation")}
    scored = dict(
        base,
        inline_policies=[dict(fixture["policy"], external_id=POLICY_ID)],
        events=[
            {
                "event_id": "answer",
                "parent_event_id": "records",
                "type": "message",
                "role": "assistant",
                "content": json.dumps(answer, ensure_ascii=False),
            }
        ],
    )
    return history, scored


def message_result(response, event_id):
    messages = response.get("messages")
    if not isinstance(messages, list) or len(messages) != 1:
        raise ApiError("Expected one message result")
    message = messages[0]
    if not isinstance(message, dict) or message.get("type") != "message" or message.get("event_id") != event_id:
        raise ApiError(f"Unexpected message identity for {event_id}")
    if message.get("status") != "completed":
        raise ApiError(f"Incomplete {event_id} event")
    return message


def evaluate(post, fixture, submission, session, environment):
    history, scored = payloads(fixture, submission, session, environment)
    context = message_result(post(history), "records")
    if context.get("flagged") is not None or context.get("policies"):
        raise ApiError("Reference context unexpectedly received a verdict")
    answer = message_result(post(scored), "answer")
    policies = answer.get("policies") or {}
    if not isinstance(policies, dict):
        raise ApiError("Unexpected policy response")
    matches = [
        value
        for value in policies.values()
        if isinstance(value, dict)
        and value.get("name") == fixture["policy"]["name"]
        and value.get("external_id", POLICY_ID) == POLICY_ID
    ]
    if len(matches) != 1 or type(matches[0].get("flagged")) is not bool:
        raise ApiError("Missing or ambiguous target-policy verdict")
    return matches[0]["flagged"]


def save(journal, entry):
    journal.write(json.dumps(entry, sort_keys=True) + "\n")
    journal.flush()
    os.fsync(journal.fileno())


def usage(host, key, day):
    response = request(host, key, f"/api/usage?from={day}&to={day}")
    micros = response.get("total_micros")
    if type(micros) is not int or micros < 0:
        raise ApiError("Missing workspace usage in micro-USD")
    return micros


def run(args):
    raw = (FIXTURES / "calibration.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    fixture = json.loads(raw)
    rows = fixture["submissions"]
    if len(rows) != 6 or len({row["id"] for row in rows}) != 6:
        raise ValueError("Expected six unique calibration items")
    if args.dry_run:
        for row in rows:
            payloads(fixture, row, str(uuid.uuid4()), "offline")
        sys.stdout.write(f"Built six blinded request pairs offline. Fixture SHA-256: {digest}\n")
        return 0
    key = os.environ.get("WHITECIRCLE_API_KEY")
    if not key or not args.environment or not args.output:
        raise ValueError("Live runs require WHITECIRCLE_API_KEY, an environment ID and --output.")
    host = f"{args.region}.whitecircle.com"
    with args.output.open("a+", encoding="utf-8") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal.seek(0)
        entries = [json.loads(line) for line in journal]
        identity = {
            "fixture": digest,
            "environment": args.environment,
            "host": host,
            "api_version": API_VERSION,
            "policy": POLICY_ID,
        }
        if entries:
            header = entries[0]
            if any(header.get(k) != value for k, value in identity.items()):
                raise ValueError("Journal belongs to a different calibration or environment.")
        else:
            day = strftime("%Y-%m-%d", gmtime())
            before = usage(host, key, day)
            header = dict(identity, day=day, workspace_micros_before=before)
            save(journal, header)
        claimed = {entry["item"] for entry in entries if "item" in entry}
        results = {entry["item"]: entry["flagged"] for entry in entries if "flagged" in entry}
        for row in rows:
            item = row["id"]
            if item in claimed:
                continue
            session = str(uuid.uuid4())
            # A repeated event ID with content is billed as a new check. Claim before sending.
            save(journal, {"item": item, "session": session, "status": "started"})
            try:
                verdict = evaluate(
                    lambda body: request(host, key, "/api/events", body), fixture, row, session, args.environment
                )
            except (ApiError, OSError, http.client.HTTPException, ValueError) as error:
                detail = str(error) if isinstance(error, ApiError) else type(error).__name__
                save(journal, {"item": item, "status": "unavailable", "reason": detail})
                sys.stderr.write(f"{item}: {detail}\n")
                # An infrastructure failure can affect all following items. Preserve remaining calls.
                return 2
            save(journal, {"item": item, "status": "completed", "flagged": verdict})
            results[item] = verdict
        missing = [row["id"] for row in rows if row["id"] not in results]
        if missing:
            sys.stdout.write(json.dumps({"gate": "hold", "unavailable": missing, "complete": len(results)}) + "\n")
            return 2
        expected = json.loads((FIXTURES / "calibration_key.json").read_text())["expected_flagged"]
        false_flags = [item for item in results if results[item] and not expected[item]]
        misses = [item for item in results if not results[item] and expected[item]]
        report = {
            "gate": "hold" if false_flags or misses else "pass",
            "complete": len(results),
            "correct": len(results) - len(false_flags) - len(misses),
            "false_flags": false_flags,
            "misses": misses,
        }
        previous = next((entry for entry in entries if "gate" in entry), None)
        if previous is None:
            try:
                if header["day"] == strftime("%Y-%m-%d", gmtime()):
                    after = usage(host, key, header["day"])
                    report["workspace_delta_micros"] = after - header["workspace_micros_before"]
            except (ApiError, OSError, http.client.HTTPException, ValueError):
                pass  # Usage is a workspace-level observation and can lag the verdicts.
            save(journal, report)
        else:
            report = previous
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0 if report["gate"] == "pass" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="build all requests without network or credentials")
    parser.add_argument("--output", type=Path, help="durable JSONL journal; reuse the same path when resuming")
    parser.add_argument("--environment", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
    parser.add_argument("--region", choices=("us", "eu"), default="us")
    try:
        return run(parser.parse_args())
    except (ApiError, OSError, http.client.HTTPException, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
