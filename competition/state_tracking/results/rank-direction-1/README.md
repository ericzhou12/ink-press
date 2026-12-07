# Changing which correct answers earn more changes how much Inkling writes

**The registered comparison passed.** Giving higher rewards to shorter correct
training replies reduced mean generated length by **43.49%** compared with
permuting the same rewards among correct replies. Both models solved 59 of 60
development questions. Each got one question right that the other missed. An exploratory check found
shorter replies on all 60 prompts and higher mean credit in all ten sets.

The [design](design.md) held the 282 training prompts, eight sampled replies per
prompt, order, per-prompt reward distributions and training recipe fixed. Incorrect
training replies kept zero. Each run started from Inkling 2 Mini and used offline
GRPO for 71 steps at training seed 2. The three models saw the same 60 development
questions at sampling seed 0 with a 768-token cap.

| Higher reward goes to | Correct | Cutoffs | Mean tokens | Mean tokens on 45 shared successes | Mean credit |
|---|---:|---:|---:|---:|---:|
| Shorter correct replies | 59/60 | 0 | 222.22 | 216.04 | 0.69846 |
| Permuted correct replies | 59/60 | 1 | 393.20 | 350.16 | 0.48802 |
| Longer correct replies | 46/60 | 14 | 593.55 | 536.91 | 0.22715 |

All three completed every request. Credit is the fraction of the generation
allowance left on a correct, normally stopped answer. Every other answer earns
zero. The primary short-versus-permuted contrast had a positive lower interval
endpoint, shorter replies and no net accuracy loss. The predicted length ordering
also held on the 45 questions all three solved. Truncation alone cannot explain
the ordering. All 14 misses for the long-reward model were cutoffs, so its lower
accuracy here does not tell us how often it could solve the tasks with more room.

| First model relative to second | Credit difference | 95% interval | Gains / losses | New / removed cutoffs |
|---|---:|---:|---:|---:|
| Short − permuted | +0.21044 | +0.15977 to +0.26348 | 1 / 1 | 0 / 1 |
| Short − long | +0.47131 | +0.40310 to +0.53765 | 13 / 0 | 0 / 14 |
| Permuted − long | +0.26087 | +0.21929 to +0.30951 | 14 / 1 | 1 / 14 |

This isolates the effect of assigning the available rewards differently in this
recipe. The intervals resample ten whole question sets 2,000 times. They do not
capture variation across training seeds or permutations. There was one of each.
The comparison uses known development prompts and a different seed from the
candidate adapter. It cannot establish a general accuracy gain, explain how the
model tracks state internally or separate the effect of reward ranking from
the number of tokens receiving each gradient sign.

See the [exploratory breakdown](text.md) for where the two models saved tokens on matched successful replies.

## Evidence

The [three raw directories](raw), [file hashes](raw/sha256.json) and
[checkpoint checks](raw/verified-checkpoints.json) were pushed in `bedb5dc5`
before grading. The three distinct adapter files, training states and adapter
configs on the volume matched all nine recorded digests. The [operations note](operations.md)
records the different time limits. Each arm finished inside its limit. Modal's
per-app meter on December 7 at 16:11 UTC showed $7.14, $10.72 and $12.85 in arm
order, $30.71 before rounding individual amounts, against the $62 reservation.
The workspace showed $0 billed at the check. The figures can lag.

Verify the [full readout](readout.json) from the repository root.

```bash
D=competition/state_tracking/results/rank-direction-1
python -m competition.state_tracking.rank_readout "$D/raw" \
    --revision 571ae517d81e7e6bf70cd7079192422e4c97d5ec | cmp - "$D/readout.json"
```
