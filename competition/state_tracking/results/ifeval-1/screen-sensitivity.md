# How much harm could an 80-prompt screen miss?

This is a design calculation using hypothetical pass rates, written during
collection on December 9 before opening any replies or grades. It changes
neither the [registered decision](design.md) nor the model choice.

Suppose a quarter of prompts change pass status and the adapter's true pass
rate is ten percentage points lower. For example, the release alone passes
17.5% of prompts and the adapter alone passes 7.5%. In repeated independent
samples of 80 prompts, the registered rule would flag harm **54.4%** of the
time. It would return “no loss seen” **15.1%** of the time, even with that
ten-point loss. The rest would be inconclusive.

A change in pass status is a gain or a loss on a paired prompt. Its
probability matters because two models can have the same overall pass rate
while solving quite different prompts.

| Assumed loss in pass rate | Prompts changing status | Harm flagged | Inconclusive | No loss seen |
|---:|---:|---:|---:|---:|
| 0 points | 10% | 0.4% | 10.1% | 89.4% |
| 0 points | 25% | 4.6% | 17.0% | 78.4% |
| 0 points | 50% | 11.8% | 17.2% | 71.0% |
| 5 points | 25% | 21.5% | 32.9% | 45.6% |
| 10 points | 10% | 55.4% | 41.0% | 3.5% |
| 10 points | 25% | 54.4% | 30.5% | 15.1% |
| 10 points | 50% | 53.3% | 23.1% | 23.6% |
| 15 points | 25% | 85.5% | 12.3% | 2.2% |

These are probabilities of labels **given the assumptions**. They cannot
tell us the probability of harm given a label. The actual panel is a fixed
draw from a finite benchmark, and related prompts may share failure modes.
The 121 individual instructions do not give 121 independent observations.
Report both raw pass counts, gains, losses and the paired interval alongside
the verdict. “No loss seen” alone gives no assurance of equal performance.

## What a larger follow-up would have to change

The harm threshold is itself ten percentage points. With a true loss of
exactly that size, increasing the sample puts the threshold near the center
of the distribution. At 25% changing status, flagging ten points or worse
has probability 54.4% with 80 prompts and 52.2% with 320. More prompts
increase precision without making this rule reliable at its own boundary.

A future study could instead decide in advance how often it can tolerate
a false alarm at zero loss and a miss at ten points. For illustration,
flagging a net loss of 16 or more out of 320 would yield a 4.1% false alarm
rate and 97.1% detection probability under the 25% scenario. At 50%
changing status the same rule gives 11.0% and 90.6%. Before choosing a
sample size or threshold, use a separate pilot to bound disagreement and
account for dependence between prompts. This example specifies no new run.

## Exact calculation

For a disagreement rate q and a loss d in percentage points, the probabilities
of gain, tie and loss are (q − d)/200, (200 − 2q)/200 and (q + d)/200.
Starting from net loss zero, convolve this three-way distribution once per
prompt. Integer weights keep the enumeration exact up to the last division.
No roster, answers, external packages or random draws are needed.

```python
def screen(n, q, d, flag, clear):
    assert 0 <= d <= q <= 100 and clear < flag
    counts = [1]
    for _ in range(n):
        new = [0] * (len(counts) + 2)
        for j, count in enumerate(counts):
            new[j] += count * (q - d)
            new[j + 1] += count * (200 - 2 * q)
            new[j + 2] += count * (q + d)
        counts = new
    assert sum(counts) == 200**n
    # Position n + k represents k more losses than gains.
    red = sum(counts[n + flag:])
    green = sum(counts[:n + clear + 1])
    return [round(100 * v / 200**n, 1) for v in (red, 200**n - red - green, green)]

for d, q in [(0, 10), (0, 25), (0, 50), (5, 25), (10, 10), (10, 25), (10, 50), (15, 25)]:
    print(d, q, screen(80, q, d, flag=8, clear=3))
print(screen(320, 25, 10, flag=32, clear=12)[0])
for q in (25, 50):
    print(q, [screen(320, q, d, flag=16, clear=15)[0] for d in (0, 10)])
```
