# The same instruction can require two different numbers

In two development questions, step 5 says to remove two units from Amber.
Amber started at 29 in both. In one history, Amber sent out 7 and then 6,
leaving 16. In the other it received 8 and lost 4, leaving 33. The entry
wrote **14** and **31** respectively. Both questions ask about Juniper.
Neither Amber update can change the answer.

This is a stricter version of the [number check](README.md). A rule that
sees only the current instruction and the starting counts would give the
same result twice. We asked how often the written numbers distinguish
the histories. This retrospective analysis uses existing development runs
only. It changes no grades, rewards or model choices.

## Same score, different failure

On the [36 replication questions](../seed-stability-1/README.md), all four
models got every final answer right. All four also distinguished **30 of
31** selected pairs. They missed different pairs for different reasons.

- In set 0004 at step 8, one release line included both candidate numbers,
  13 and 19, in an inventory of several bins. The rule rejected it even
  though the target count appeared.
- In set 0005 at step 12, two histories required Birch to go from 23 to 28
  and from 27 to 32. The release recorded both results. In the first history
  (depth 1), **all three GRPO training seeds wrote 25**. Each had recorded
  Birch as 23 at step 5, and steps 6 through 11 left it alone. All three
  called the update irrelevant and correctly returned 20 for Juniper.

The second case shows how the benchmark can reward a correct answer alongside
an incorrect written count. We cannot infer what the model would have said
if asked about Birch, why it wrote 25, or how often RL causes such errors.
The three adapters used the same training data and decoding seed.

## How often did the numbers distinguish the histories?

Each cell counts pairs where both segments contain their own result and
neither contains the other result. The last column uses a different reader
that takes just the last digit sequence in each segment. It can miss a
correct update followed by a list of other counts.

| Questions | Model | Sampling seed | All eligible | Strict | Strict, last number |
|---|---|---:|---:|---:|---:|
| Original 60 | Release | 0 / 1 / 2 | 163 / 156 / 160 of 175 | 30 / 32 / 30 of 33 | 25 / 29 / 22 of 33 |
| Original 60 | Entry | 0 / 1 / 2 | 167 / 155 / 164 of 175 | 31 / 26 / 31 of 33 | 31 / 25 / 30 of 33 |
| Original 60 | Sampled-response SFT | 0 | 162/175 | 31/33 | 27/33 |
| Original 60 | Short / shuffled / long reward, training seed 2 | 0 | 167 / 161 / 136 of 175 | 31 / 33 / 28 of 33 | 31 / 25 / 11 of 33 |
| New 36 | Release | 0 | 95/102 | 30/31 | 19/31 |
| New 36 | GRPO, training seeds 0 / 2 / 3 | 0 | 95 / 95 / 95 of 102 | 30 / 30 / 30 of 31 | 28 / 29 / 28 of 31 |

The apparent advantage under the last-number rule is sensitive to format.
For the original 60, training seed 2 trails the shuffled control 31 to 33
under the main strict rule and leads 31 to 25 under the last-number rule.
The defensible finding is that many history-specific numbers remain in the
shorter text. These readings do not establish improved state tracking.

## Selection and checks

1. Within each six-question set, match two questions with identical starting
   counts, queried bin and verbatim instruction at the same position.
   Require an addition, removal or doubling on the same bin with different
   post-update counts. Keep every such pair.
2. For the strict comparison, exclude either update if it can affect that
   question's final answer. Exclude both if either result appears as a number
   in either prompt, equals either correct answer or equals either incoming
   target count. This still allows a matching number elsewhere in the notes.
3. Read only the first segment with that step label, ending at another label
   or newline. Exclude the label itself. Missing lines, ambiguous mentions
   and cutoffs stay in the denominator. Never use the final response as a
   source of digits. No pair matched exclusively in the reversed direction.
4. These pairs overlap. Original strict results cover **47 distinct step
   positions across 32 questions in eight sets**. The replication has **32
   across 22 in six sets**. Taking only the first strict pair per set, ordered
   by position then depths, gives 8/8, 7/8, 8/8 for both original models
   across sampling seeds and 5/6 for every replication model. These are
   descriptive counts. The two samples stay separate.

The [audit](../../same_instruction.py) checks the source archives before
reading the notes. The [counts](same-instruction.json) include every model
and both reading rules. Rebuild offline from the repository root.

```sh
python -BS -m competition.state_tracking.same_instruction | cmp - competition/state_tracking/results/written-updates/same-instruction.json
```
