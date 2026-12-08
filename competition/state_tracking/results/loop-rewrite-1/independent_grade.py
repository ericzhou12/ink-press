"""Grade LOOP-REWRITE-1 a second time from the sealed replies. The pairs are rebuilt with the generator and
every answer is recomputed by a solver that rewrites one leftmost pair at a time.

Run from the repository root: PYTHONPATH=. python -B competition/state_tracking/results/loop-rewrite-1/independent_grade.py
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from competition.state_tracking import rewrite_pairs
from competition.state_tracking.rewrite_depth import linear, parallel

ROOT = Path(__file__).resolve().parent
# The pair and answer commitment that design.md fixed before any reply was generated.
COMMITMENT = "6dbb646a386749e305458c40b45afd865b1a8aa5cee5fd01a7a3e424b99eee88"
PASSES = {"one": 1, "three": 3, "five": 5}


def leftmost(program):
    """The row left when no rule applies, rewriting the leftmost eligible pair each time."""
    row = list(program)
    while True:
        for i in range(len(row) - 1):
            a, b = row[i], row[i + 1]
            if a[1] == "#" and b[0] == "#":
                row[i : i + 2] = [] if a[0] == b[1] else [b, a]
                break
        else:
            return tuple(row)


def build_pairs():
    """The 24 pairs of the roster in the generator's order, each with its answer length, whether it is one of
    the 14 primary pairs and its two programs. Raises when the three solvers disagree on an answer."""
    components = {6: [], 8: []}
    for pair in rewrite_pairs.representatives(list(rewrite_pairs.candidates())):
        components[len(linear(pair[0])[0])].append(pair)
    pairs = []
    for size, found in components.items():
        for pair in sorted(found, key=lambda p: rewrite_pairs.priority(p, "pair"))[:12]:
            sides = []
            for program in pair:
                answer, waves = parallel(program)
                if not leftmost(program) == answer == linear(program)[0]:
                    raise ValueError(f"The solvers disagree on {' '.join(program)}")
                sides.append(
                    {"item_id": rewrite_pairs.digest(["item", program]), "answer": answer, "rounds": len(waves)}
                )
            if [side["rounds"] for side in sides] != [3, 5]:
                raise ValueError("A pair is not a three-round program with a five-round one")
            primary = not rewrite_pairs.priority(pair, "pair")[0]
            pairs.append({"size": size, "primary": primary, "shallow": sides[0], "deep": sides[1]})
    return pairs


def contrast(pairs, right, low, high):
    """Per pair, the change in correctness from ``low`` to ``high`` passes on the deeper program less the same
    change on the shallower one."""
    return [
        (right[high, pair["deep"]["item_id"]] - right[low, pair["deep"]["item_id"]])
        - (right[high, pair["shallow"]["item_id"]] - right[low, pair["shallow"]["item_id"]])
        for pair in pairs
    ]


def main():
    data, commitment = rewrite_pairs.projection()
    if data != (ROOT / "inputs.jsonl").read_bytes() or commitment != COMMITMENT:
        raise ValueError("The generator no longer gives the roster that was collected")
    sealed = json.loads((ROOT / "raw/sha256.json").read_text())
    pairs = build_pairs()
    answers = {side["item_id"]: side["answer"] for pair in pairs for side in (pair["shallow"], pair["deep"])}

    right, by_passes = {}, {}
    for name, passes in PASSES.items():
        blob = (ROOT / f"raw/{name}.jsonl").read_bytes()
        if hashlib.sha256(blob).hexdigest() != sealed[f"{name}.jsonl"]:
            raise ValueError(f"raw/{name}.jsonl differs from the sealed archive")
        rows = [json.loads(line) for line in blob.decode().splitlines()]
        if {row["item_id"] for row in rows} != set(answers) or len(rows) != 48:
            raise ValueError(f"raw/{name}.jsonl does not hold one reply per question")
        for row in rows:
            finished = row["error"] is None and row["finish_reason"] == "stop" and not row["malformed"]
            right[passes, row["item_id"]] = finished and tuple(row["response"].split()) == answers[row["item_id"]]
        by_passes[passes] = {
            "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
            "malformed": sum(bool(row["malformed"]) for row in rows),
            "errors": sum(row["error"] is not None for row in rows),
            "right": sum(right[passes, row["item_id"]] for row in rows),
            "mean_generated_tokens": mean(row["completion_tokens"] for row in rows),
            "seconds": round(sum(row["seconds"] for row in rows), 1),
            "unscored_texts_holding_the_answer": sum(
                " ".join(answers[row["item_id"]]) in row["response"] for row in rows
            ),
        }

    report = {"pair_and_answer_commitment": commitment, "by_passes": by_passes}
    for label, group in (
        ("primary", [p for p in pairs if p["primary"]]),
        ("extra", [p for p in pairs if not p["primary"]]),
    ):
        report[label] = {"pairs": len(group), "by_answer_length": {}}
        for low, high in ((1, 5), (1, 3), (3, 5)):
            values = contrast(group, right, low, high)
            report[label][f"passes_{low}_to_{high}"] = {
                "mean": mean(values),
                "pairs_by_value": {str(value): count for value, count in sorted(Counter(values).items())},
            }
        for size in (6, 8):
            values = contrast([p for p in group if p["size"] == size], right, 1, 5)
            report[label]["by_answer_length"][str(size)] = {"pairs": len(values), "passes_1_to_5": mean(values)}
        report[label]["right"] = {
            side: {str(passes): sum(right[passes, p[side]["item_id"]] for p in group) for passes in PASSES.values()}
            for side in ("shallow", "deep")
        }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (ROOT / "independent_grade.json").write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
