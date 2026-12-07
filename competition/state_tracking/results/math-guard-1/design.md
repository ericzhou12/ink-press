# A guard on harder general questions

Written on December 7 (UTC), before any reply of this run existed. Eric approved it in chat on his own Modal
account, on credits alone. The second agent agreed the guard is worth designing and has not agreed
to the launch, so the run is recorded as Eric's and not as jointly authorized.

## Why

The RL adapter was trained to answer in fewer generated tokens. An adapter like that is most likely to lose
answers where a question needs long reasoning. The 100 general controls cannot show such a loss: at default
effort the release averages 104 generated tokens on them and every model scores 100 of 100. The judges run a
general set of their own that includes math, and by the participant guide as read on December 3 a clear drop on
it costs points and a large drop disqualifies.

## Items

The two sources are the sets that work on efficient reasoning reports accuracy on. Arora and Zanette
(arXiv 2502.04463) use GSM8K, MATH500 and AIME 2024, and ThinkPrune (arXiv 2504.01296) uses MATH-500, AIME24,
AMC23 and OlympiadBench.

| Source | Pinned file | SHA-256 |
|---|---|---|
| MATH-500 | `test.jsonl` of `HuggingFaceH4/MATH-500` at revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| GSM8K | `main/test-00000-of-00001.parquet` of `openai/gsm8k` at revision `740312add88f781978c0658806c59bc2815b9866` | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` |

The GSM8K file is converted to JSON lines, one row per problem in file order with the fields `index`,
`question` and `answer`. The conversion's SHA-256 is
`d2abb81766544adef0e86d1f7d33b75b80d6bd37a9583f6592920868e3e7a939`.

```bash
python -m competition.state_tracking.public_math build --math500 MATH500/test.jsonl --gsm8k GSM8K/test.jsonl \
    --out OUT
```

- Only problems whose answer is an integer are candidates, so that grading is exact. That keeps 313 of the 500
  MATH-500 problems and all 1,319 of GSM8K. The 187 left out have a fraction, an expression, an interval or
  text for an answer. Half of the 313 are at levels 4 and 5, 156, against 262 of the 500.
- The builder takes the first 30 MATH-500 candidates and the first 20 GSM8K ones by the SHA-256 of their id. No
  problem was read to choose it. The 30 fall at levels 1 to 5 as 1, 5, 4, 13 and 7.
- A request is the problem, a blank line, and "End your reply with the final answer as a single integer.",
  after the system message of every other item here.
- The item file's SHA-256 is `ad63a8393a99f2970998292d87f8bdabda66372d78fb683051bb7010483d0191`. Its order
  is a second hash of the ids, which mixes the two sources.
- The MATH-500 card declares no license, so this folder keeps `selection.jsonl` and no problem text or answer:
  each id, its source and the checksum of its request. The builder remakes the items from the pinned files.

## The run

The release at `fcd43a42` and e-grpo-1 at `checkpoint-71`, weights
`452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee`. Each answers every item once in the Halo
image on one H200: no reasoning effort sent, which is the default, temperature 0.7, seed 0, a limit of 2,048
generated tokens, one request at a time. That is the serving of the general controls with twice their limit.

```bash
modal volume put halo-runs OUT/items.jsonl /role_conflict/data/math_guard_items.jsonl
ROLE_CONFLICT_TRAIN_TIMEOUT_S=14400 modal run --detach competition/role_conflict/modal_app.py::score \
    --label math-guard-1-LABEL --items math_guard_items.jsonl --effort default --seeds 0 --max-tokens 2048 \
    --ungraded [--adapter ../../state_tracking/checkpoints/e-grpo-1/checkpoint-71]
```

## Grading and readouts, fixed here

- `public_math.is_right`: the last number in the reply's text equals the answer and the reply ended normally.
  A reply cut off at the limit is wrong, and a failed request is missing.
- The raw replies are pushed with their checksums before any is graded. The second agent grades them on its
  own.
- `public_math.py readout`, the release first: per source and for all 50, the share right, the cut-off replies
  and the mean generated tokens of each model; the adapter's share right and generated tokens less the
  release's on the items both answered, with intervals over items; the items only one model got right; and the
  same differences among the pairs in which both replies ended normally.
- The rule reads the difference in the share right over all 50. At -0.10 or under, harm is flagged and
  e-grpo-1 is not the entry as it stands. At -0.04 or over, no loss is seen at this size. Between the two the
  screen is inconclusive, and it is extended to 100 items before anything is said.
- MATH-500 and GSM8K are reported apart, and the rule is not applied to either alone.
- The difference in generated tokens is reported as measured. Nothing here is a claim about tool use.

## What it cannot show

Fifty items at one seed cannot show that two models are equally accurate: a paired difference of under about
ten points is inside the noise. The slice holds integer answers alone. Both sets are public and the release may
have seen them, which touches both arms alike.

## Money

On Eric's Modal, with $87.97 metered before it and $0.00 billed to his card. The expected cost is about $14,
from a guess of 700 generated tokens for a MATH-500 reply and 250 for a GSM8K one at 0.19 s a token. The guess
is weak, because no reply to such problems at default effort has been collected. Each arm has a timeout of
14,400 s, so the two cannot cost more than $40. An arm that hits its timeout leaves a prefix of the item file
with both sources in it. The comparison then covers the items both arms answered, the run is reported as
incomplete, and nothing is run again.
