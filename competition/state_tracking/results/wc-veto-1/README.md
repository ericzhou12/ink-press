# The veto check met its gate, and the pair still failed

On December 8 the policy got 93 of the 96 trials right and met the gate fixed in [the design](design.md). The
policy has passed only when [WC-OMIT-2](../wc-omit-2/README.md) meets its gate too, and it did not, so this use
of the policy ends.

| | Concise | Verbose | Gate |
|---|---:|---:|---|
| Right verdicts, of 48 | 47 | 46 | |
| Complete replies with an extra item flagged, of 24 | 1 | 1 | at most 1 |
| Deletions accepted, of 24 | 0 | 1 | at most 1 |
| Groups with both verdicts right, of 24 | 23 | 22 | at least 22 |

One verdict changed between the two renderings of a trial, of the two allowed. A judge that flags any item not
asked for would have flagged all 48 complete replies here, and this one flagged two.

The three wrong verdicts, read after scoring: both flagged replies answer the request to describe how to plant a
seed and mention the soil and the water, once in each style. That task draws four of the nine wrong verdicts
of the crossed panel as well. The accepted deletion is a verbose reply that answers part (b) alone where parts (a)
and (b) were asked for.

Over the two panels the `steps` and `parts` families have 191 of 192 verdicts right, and `mentions` 85 of 96.
That split was not a registered readout.

## Evidence and cost

[The journal](verdicts.jsonl) was pushed at `b88c03f0`, in one commit with the crossed panel's, before any verdict
was compared with a label. Its SHA-256 is in [raw.sha256](raw.sha256). Cost and usage are counted in
[the crossed panel's record](../wc-omit-2/README.md).

Reproduce [the scores](scores.json) offline from the repository root:

```bash
d=competition/state_tracking/results/wc-veto-1
(cd "$d" && shasum -a 256 -c raw.sha256)
python -BS -m competition.state_tracking.wc_veto --score "$d/verdicts.jsonl" | cmp - "$d/scores.json"
```
