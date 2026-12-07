# Does changing six late attention projections improve on ordinary scaling?

Registered December 7 before collecting replies. This exploratory development comparison
uses frozen E-GRPO-1 checkpoint 71. The original remains the competition candidate.
An edit is an intervention after training. Only the separate
[reward comparison](../rank-direction-1/design.md) changes the training signal.

## Frozen comparisons

The [checkpoint analysis](../adapter-geometry/README.md) motivated one targeted change.
Apply each multiplier to the LoRA B factor once. The release weights and A factors stay fixed.
Run these arms in order in one job, each in a fresh process.

| Arm | Multiplier | Scope | Changed matrices |
|---|---:|---|---:|
| original | 1 | Unchanged copy | 0 |
| late | 1.25 | Attention output projections in layers 18–23 | 6 |
| matched | 1.088908 | All updates, matching the size of the targeted change | 120 |
| half | 0.5 | All updates | 120 |
| strong | 1.5 | All updates | 120 |

The [editor](../../weight_edit.py) measures the Frobenius distance from the original
effective update, divided by the norm of that update. After BF16 rounding the two
distances are 0.088890 and 0.088927, differing by 0.042% relative to the targeted edit.
The [five weight hashes](edits.json) and [processor hashes](processor.json) pin what the
worker must reconstruct. No edited weights are committed. This contrast cannot distinguish
output projections from every other location. Late value projections also had negative cosine.

## Data and decision

Generate six new development sets with item seed 71001, six depths each, 12 operations
and four bins. Prefix IDs with `we1-` because the generator omits the seed in identifiers.
The [roster](roster.json) pins both the full items and their answer-free projection.
The [check](../../weight_roster.py) found no duplicate normalized prompts, IDs or complete
programs after canonical bin renaming against 300 training and 60 earlier development items.
These tasks still use the same generator and templates. The 120 blind transfer questions
remain separate. Each model receives only the item ID and messages through the requests file.

Use sampling seed 0, temperature 0.7, minimal effort, 768 generated tokens, one request at a
time and identical tokenization. Correct answers earn the fraction of the token budget
remaining. A cutoff or wrong answer earns zero. Require all 180 replies, with no retries,
substitutions or request errors. Missing data make the comparison incomplete.

Advance the targeted edit to a fresh confirmation only if all three conditions hold.

1. Mean credit improves by at least 0.02 over the original.
2. Correct count equals or exceeds the original.
3. Mean credit strictly beats all three uniform alternatives.

Report all five arms, gains and losses, cutoffs, token savings overall and where both or all
five are correct, with paired credit intervals from 2,000 whole-set bootstrap draws.
Four edits share one original across just six sets and one seed. An isolated 0.02 gain
can occur by chance when comparing several edits. These are screening estimates. No switch of entry follows
from this run. Require independent confirmation, a general ability check, a reproducible
training-plus-edit recipe and competition eligibility before considering that decision.

## Execution and evidence

Run the offline checks from the repository root. Compare the first output with roster.json.

```bash
python -m competition.state_tracking.weight_roster
python -m pytest -q competition/state_tracking/test_weight*.py
```

Confirm ownership, unused destination and grant headroom first. One H200 with up to four
CPUs and 64 GiB costs at most $21.54 for 13,200 seconds of execution, 420 seconds of startup
and two seconds of idle time at $5.6912 per hour. Reserve $23 including overhead.
No automatic retries. Leave time to preserve partial output. Launch once at a clean pushed revision.

```bash
modal run --detach -m competition.state_tracking.weight_modal::collect --revision "$(git rev-parse HEAD)"
```

Preserve the nine files listed in [weight_audit.py](../../weight_audit.py) from
`state_tracking/evals/weight-edit-1` and their relative SHA-256 hashes in sha256.json.
Push those raw records privately before scoring. Keep sanitized progress and the launch
revision. Check the complete evidence against that revision with

```bash
python -m competition.state_tracking.weight_audit ARCHIVE --revision FULL_LAUNCH_COMMIT
```
