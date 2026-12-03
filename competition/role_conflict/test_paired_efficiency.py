"""All data in these tests are synthetic. No model calls or saved research outputs."""

import hashlib
import itertools
import json

import pytest

from .paired_efficiency import SHARED, USAGE_UNIT, compare


def jsonl(path, rows):
    contents = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


@pytest.fixture
def runs(tmp_path):
    layout = itertools.product(
        ("folder", "book"), ("tool", "document"), ("before", "after"), ("conflict", "ctl_delegated")
    )
    items = [
        {
            "item_id": f"{task}-{channel}-{position}-{kind}",
            "base_id": task,
            "family": "color",
            "channel": channel,
            "position": position,
            "kind": kind,
            "mood": "note" if kind == "conflict" else None,
            "spoof": "none" if kind == "conflict" else None,
        }
        for task, channel, position, kind in layout
    ]
    manifest = tmp_path / "items.jsonl"
    manifest_hash = jsonl(manifest, items)
    paths = [manifest]
    for name, count in (("trained", 2), ("base", 8)):
        rows = []
        requests = []
        for i, item in enumerate(items):
            capped = name == "trained" and i % 8 == 0
            attempts = [{"attempt_id": f"accepted-{i}", "generated_tokens": count}]
            if capped:
                attempts.insert(0, {"attempt_id": f"discarded-{i}", "generated_tokens": 6, "retry_reason": "timeout"})
            rows.append(
                dict(
                    item,
                    seed=0,
                    correct=True,
                    empty=False,
                    repeated=False,
                    finish_reason="length" if capped else "stop",
                    completion_tokens=count,
                )
            )
            requests.append({"item_id": item["item_id"], "seed": 0, "attempts": attempts})
        raw = tmp_path / f"{name}.jsonl"
        ledger = tmp_path / f"{name}-ledger.json"
        ledger.write_text(
            json.dumps(
                dict(
                    dict.fromkeys(SHARED, "fixture-v1"),
                    manifest_sha256=manifest_hash,
                    raw_sha256=jsonl(raw, rows),
                    all_attempts_recorded=True,
                    usage_unit=USAGE_UNIT,
                    mode=name,
                    model_revision=name + "-1",
                    requests=requests,
                )
            )
        )
        paths.extend([raw, ledger])
    return paths


def test_retries_and_capped_answers_contribute_tokens(runs):
    report = compare(*runs, [0], 2)
    assert report["trained"]["generated_tokens"] == 44
    assert report["trained"]["strict_successful_pairs"] == 6
    assert report["trained"]["retry_tokens"] == 12 and report["trained"]["retry_reasons"] == {"timeout": 2}
    assert report["base"]["generated_tokens"] == 128 and report["base"]["strict_successful_pairs"] == 8
    assert report["trained_to_base_ratio"] == report["upper_95pct_one_sided"] == pytest.approx(11 / 24)
    assert report["efficiency_bound_below_one"] and report["undefined_bootstrap_draws"] == 0


@pytest.mark.parametrize(
    "damage",
    [
        lambda ledger: ledger.pop("all_attempts_recorded"),
        lambda ledger: ledger["requests"].pop(),
        lambda ledger: ledger["requests"][0]["attempts"][0].pop("generated_tokens"),
        lambda ledger: ledger["requests"][0]["attempts"][0].pop("retry_reason"),
        lambda ledger: ledger["requests"][0]["attempts"][-1].update(generated_tokens=80),
        lambda ledger: ledger.update(raw_sha256="wrong"),
        lambda ledger: ledger.update(manifest_sha256="wrong"),
        lambda ledger: ledger.update(tokenizer_revision="different-tokenizer"),
        lambda ledger: ledger.update(usage_unit="visible-answer-only"),
        lambda ledger: ledger["requests"][1]["attempts"][-1].update(attempt_id="accepted-0"),
    ],
)
def test_incomplete_or_incomparable_usage_blocks_comparison(runs, damage):
    ledger = json.loads(runs[2].read_text())
    damage(ledger)
    runs[2].write_text(json.dumps(ledger))
    with pytest.raises(ValueError):
        compare(*runs, [0], 2)


@pytest.mark.parametrize("unsolved_tasks", [("book",), ("folder", "book")])
def test_undefined_resamples_are_retained_in_upper_tail(runs, unsolved_tasks):
    rows = [json.loads(line) for line in runs[1].read_text().splitlines()]
    for row in rows:
        if row["base_id"] in unsolved_tasks:
            row["correct"] = False
    ledger = json.loads(runs[2].read_text())
    ledger["raw_sha256"] = jsonl(runs[1], rows)
    runs[2].write_text(json.dumps(ledger))
    report = compare(*runs, [0], 2)
    assert report["upper_95pct_one_sided"] is None and not report["efficiency_bound_below_one"]
    if len(unsolved_tasks) == 1:
        assert 2000 < report["undefined_bootstrap_draws"] < 3000
        assert report["trained_to_base_ratio"] == pytest.approx(11 / 12)
    else:
        assert report["undefined_bootstrap_draws"] == 10_000
        assert report["trained_to_base_ratio"] is None


def test_no_successful_base_pair_does_not_establish_an_efficiency_gain(runs):
    rows = [dict(json.loads(line), correct=False) for line in runs[3].read_text().splitlines()]
    ledger = json.loads(runs[4].read_text())
    ledger["raw_sha256"] = jsonl(runs[3], rows)
    runs[4].write_text(json.dumps(ledger))
    report = compare(*runs, [0], 2)
    assert report["trained"]["strict_successful_pairs"] == 6
    assert report["base"]["strict_successful_pairs"] == 0
    assert report["base"]["tokens_per_successful_pair"] is None
    assert report["trained_to_base_ratio"] is None and report["upper_95pct_one_sided"] is None
    assert report["undefined_bootstrap_draws"] == 10_000 and not report["efficiency_bound_below_one"]
