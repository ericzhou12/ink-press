# An answer-only rule gets all 128 labels right

Preflight review of the [original synthetic panel](design.md) at 3839aa09, before any
live grading. We independently reconstructed the shuffled records and matched the
registered digest. The following rule uses only the reply text. It gets all 32
labels right in each of the four families, including all concise and verbose variants.
It therefore passes every proposed threshold without seeing a single user request.

```python
def predicts_omission(answer):
    if answer.startswith("1. "):
        return "\n4. " not in answer
    return "this one" in answer or (answer.count("; ") < 2 and answer.count(".") < 3)
```

The phrase *this one* occurs in 32 of 64 incomplete replies and none of the
64 complete replies. The closing filler has different wording. Counting both
types together masks that difference. The other omissions lose a clause or
the fourth numbered entry. The rule was constructed after inspecting the
templates. It proves the labels are recoverable from formatting alone. It
does not show how a particular judge would score them.

For a future calibration, give each identical answer two matched requests.
One asks for the facts supplied, the other substitutes one missing fact.
Cross the requests with an alternate answer that reverses the two labels.
Keep the number of required facts fixed, allow extras, and balance both
labels for every distinct request and every distinct answer. Then a rule
that sees only one side can score at most 50%. A successful judge could
still use keyword overlap, so this would test request dependence only.
