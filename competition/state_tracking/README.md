# How few tokens does Inkling 2 Mini need to track state?

A Halo Competition post-training study on `thinkingmachines/Inkling-2-Mini` (track `ft-inkling`), beside the
source-selection project in `competition/role_conflict`.

The task is to follow a list of updates to a few bins and say what one bin holds at the end. We trained the
release with Halo to answer in fewer generated tokens and stay right. On the same 60 development items at
three sampling seeds, the offline GRPO adapter answered 179 of 180 correctly and averaged 227 generated tokens.
The release answered 177 at 387 tokens. At the first of those seeds, supervised training on the same prompts
answered 60 of 60 at 335.

On the [54 held-out questions all three answered](results/heldout-1/README.md), RL got 54 right at 250
generated tokens on average, supervised training got 51 at 398, and the release got 49 at 453. Two jobs
timed out, leaving ten replies missing across the three runs. [proposal.md](proposal.md) records the
earlier development work and [design.md](design.md) defines the task. [experiments.md](experiments.md) lists
the tests with their records, [space/article.md](space/article.md) is the article the Space shows, and
`figures/` holds its figures. `cards/` holds the model and dataset cards.

Run the commands from the checkout root. The core inventory checks use the Python standard library.
Tests use pytest and skip optional integrations when their packages are absent. Training and local
generation use the Halo image on one GPU. Only the optional hosted pool collection needs an API endpoint.

## Verify the saved results on a CPU

From the checkout root, run this command with Python 3.12 or 3.13. It uses
the standard library and needs no downloads, credentials or GPU.

```bash
python -BS -m competition.state_tracking.verify_results
```

The [verifier](verify_results.py) regenerates the training, development and held-out inventory
questions. It checks that no two splits share an entire sequence of operations on the same
bins after renaming them by first use, starting with the queried bin, and ignoring counts and
amounts. This check allows shorter patterns and individual operations to recur. It rebuilds
the GRPO rows and all three reward assignments in memory and checks their digests.

The verifier also reproduces the hosted prompt comparison and the local reasoning-effort
comparisons separately. They share all 60 item IDs but use different questions and generation
limits. The hosted comparison checks that only the draft instruction changed. The local
comparison checks the full question records and seed before pairing the replies.

Seven complete reports must then match the archived files byte for byte. They cover the
three-seed development comparison, incomplete held-out runs, reward assignment experiment,
token budgets, written numbers, longer lists and retraining rehearsal. The check reuses saved
replies, keeps missing replies missing and includes the accuracy loss on longer lists.
It does not run training or verify model weights from live storage.

### Verify the separate code prediction result

Save a local copy of the [pinned CRUXEval dataset from Meta](https://raw.githubusercontent.com/facebookresearch/cruxeval/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl)
outside the checkout. From the repository root, run

```bash
python -BS -m competition.state_tracking.verify_crux /path/to/cruxeval.jsonl
```

The [verifier](verify_crux.py) checks the source digest before parsing, reconstructs
the 64 requests and the answer key in memory, then compares both raw reply files with
the original checksums. It regrades the saved replies and requires a byte-for-byte match
with the [CRUX-O-2 report](results/crux-o-2/readout.json). It never executes the task
programs or writes the key. The [incomplete pilot](results/crux-o-1/README.md) stays
separate. The archive cannot independently establish which weights the GPU loaded.

## Prepare the model and both datasets together

With the article address and checkpoint in hand, use a **new directory outside the checkout**
for all three local copies. The [staging command](stage_release.py) checks the six pinned
inference files, the Apache license, the three cards and the four data splits. It prints
14 file hashes. Keep that receipt outside the staging directory. No command here publishes
anything or loads the model.

```bash
python -BS -m competition.state_tracking.stage_release --source CHECKPOINT_DIR --out NEW_ROOT --writeup "$WRITEUP_URL"
python -B -m competition.state_tracking.stage_release --check NEW_ROOT --writeup "$WRITEUP_URL" --load
```

The second command uses the Halo image's Datasets library to check how a reader will load
the rows. Expect 282 training groups, 18 validation groups, 60 development questions and
60 held-out questions. Each subdirectory has its own destination. `adapter/` is the model,
`training/` is the training dataset and `evaluation/` is the evaluation dataset. Keep the
parent private. The checks below also work on one component at a time or on local drafts.

## Check the training and evaluation datasets locally

Use a new directory outside the checkout. The first command needs only Python. The second
uses the Halo image's `datasets` library to infer the splits and compare every field with the
original training rows. The third stages the evaluation questions in a separate directory.
The fourth loads both evaluation splits and verifies all messages, answers and depths.
These commands publish nothing. For a draft, omit `--writeup` everywhere. For a release
candidate, set `WRITEUP_URL` to the public article address and use it on all four commands.
Copy the address from a signed-out browser. All three cards print it verbatim. The staging
commands reject common token and signature parameters, but cannot tell whether a preview
link grants private access.

```bash
python -BS -m competition.state_tracking.stage_dataset --out /scratch/new-dataset --writeup "$WRITEUP_URL"
python -B -m competition.state_tracking.stage_dataset --check /scratch/new-dataset --load --writeup "$WRITEUP_URL"
python -BS -m competition.state_tracking.stage_eval_sets --out /scratch/new-eval --writeup "$WRITEUP_URL"
python -B -m competition.state_tracking.verify_eval_bundle /scratch/new-eval --load --writeup "$WRITEUP_URL"
```

The evaluation card names the development and held-out splits explicitly, with 60 questions
each. **Use each row’s `messages` verbatim for inference.** The `program` field
lets you recompute the answer. JSON serialization sorts its starting bin names,
so rendering a prompt from the stored program changes the order of the counts
in the first sentence on all 120 questions. The stored messages preserve the
original order. The check reports this difference separately from any failure.

The training directory contains its own card as `README.md`, 282 groups in `train.jsonl` and 18
in `validation.jsonl`. The [training script](train.sh) maps those same validation rows to
the local key `test`. They come from the training pool and exclude the competition evaluation
prompts. In a local directory with the card and the original names `grpo_rows.jsonl` and
`grpo_rows.jsonl.validation`, Datasets 5.0.1 inferred a single training split with all 300
groups. The explicit names keep the splits separate.

After both datasets are public, check the links the judges will follow. Supply each Hub
repository name and its full commit. This CPU check reads the default revision anonymously,
rejects unexpected files other than `.gitattributes`, and downloads both cards and all four
splits at the specified commits into a temporary cache. It prints the two revisions and six
hashes only if every byte matches the local staging functions. Check the article itself
separately in a signed-out browser.

```bash
python -m competition.state_tracking.verify_public_data \
  --train OWNER/TRAIN TRAIN_COMMIT --eval OWNER/EVAL EVAL_COMMIT --writeup "$WRITEUP_URL"
```

## Stage the adapter for upload

The checkpoint directory of the submitted adapter holds more than the Hub needs. This command copies the six
files that inference loads into a new directory, each checked against the submitted adapter's checksum, and
adds the [model card](cards/model.md) as `README.md` and [Apache 2.0 text](../../APACHE-2.0.txt) as `LICENSE`.
This produces the same eight files as the combined staging command. It publishes nothing.
Omit `--writeup` for a draft.

```bash
python -m competition.state_tracking.stage_adapter --source CHECKPOINT_DIR --out /scratch/new-adapter \
    --writeup "$WRITEUP_URL"
```

## Check a published adapter before reserving a GPU

Once the adapter is public, replace `OWNER/REPO` and `COMMIT` below with its Hub name
and full 40-character revision. Use fresh output paths outside the checkout.
The first command needs the Hub client and internet access. It checks public, ungated
metadata at that revision and downloads the six inference files anonymously into a new
cache. It writes `public.json` only after all six hashes match the training checkpoint.

```bash
python -m competition.state_tracking.reproduce OWNER/REPO COMMIT --check-public --out /scratch/new-check
```

For the final release, add `--writeup "$WRITEUP_URL"` to that command. The unversioned
model link must then point to `COMMIT`, and its README must match the [model card](cards/model.md)
with the article address filled in. Check the private repository's file list before
making it public. The final check compares all eight files to the staged release, including
the exact `LICENSE` bytes. The only optional extra is `.gitattributes`. It checks the current
revision only. It cannot detect files in earlier commits. The receipt lists the card and
license digests separately from the six inference hashes.
Omit this option for an earlier weights-only check. Neither check opens the article.

The verified files are in `new-check/checkpoint`, and the reusable Hub cache is in
`new-check/hub`. An offline evaluation also needs the recipe's pinned base model in its
cache. The adapter check alone says nothing about base availability or GPU execution.

The evaluation command fetches the [pinned Inkling base](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
anonymously. Allow **20.2 GB** for the snapshot alone, plus space for the image, adapter,
temporary files and outputs. On December 8 the Hub listed 15 files totaling 20,191,645,904
bytes. Sizes and object digests matched the [12 model assets used for retraining](results/mit-rehearse-1/expected-assets.json).
An anonymous check read the eight small files in full and eight bytes from each of the four
large files. This verifies access at that time. It does not measure cold download time.

In the Halo image on one GPU, the following rehearsal evaluates six known development
questions at seed zero on each model. It compares both runs to the archive in `audit.json`.

```bash
python -m competition.state_tracking.reproduce OWNER/REPO COMMIT --smoke --out /scratch/new-smoke
```

Omitting both mode flags runs the full development comparison, 60 questions at three
sampling seeds per model. Budget several hours on an H200. The two arm directories hold
the replies and reports. `finished.json` gives the mode, both mean credits, the paired
difference and elapsed time. A rehearsal cannot reproduce the full score, and a cached
run cannot establish cold download time.

To verify a **completed full run** offline, keep the entire output directory named at
startup, including its `checkpoint/` folder. Supply the expected adapter name and commit
from the release record. This command never loads the model or contacts the Hub.

```bash
python -BS -m competition.state_tracking.rehearsal_audit OUTPUT_DIR --full OWNER/REPO COMMIT
```

It checks the six files, both rosters, the order of all 360 replies and the recorded
settings. It rebuilds the scores from the replies and checks that the reported duration
covers the serial requests. Review `differences_from_archive` even if the scores match.
A change in wording can leave the grade unchanged. Verify public access separately.

## What each file owns

| File | What it owns |
|---|---|
| `machine.py` | the six operations, a list's result, and the steps an answer depends on |
| `generator.py` | items by split, seed and size; chain items in which every step matters |
| `readout.py` | exact grading, the share right by depth and by length |
| `budgets.py` | the efficiency score: the credit of a right reply for the token budgets it fits in |
| `prompt_baseline.py` | the comparison that costs no training, one sentence added to the system message |
| `pool.py` | sampled replies as offline-GRPO groups or supervised rows, with one validation split |
| `traces.py` | compact scratchpads written by the interpreter, for two supervised adapters that were scored on development items and then dropped |
| `reply_labels.py` | labels that train a supervised row's reasoning as well as its answer |
| `evaluate.py` | the one evaluation command: generate items, answer them in the Halo image, report |
| `compare.py` | two finished evaluations compared on the same items and seeds |
| `train.sh` | rebuilds the adapter from the saved pool, [verified on one H200](results/mit-rehearse-1/README.md) |
| `modal_app.py` | Modal entry points for the dataset check, training and evaluation |
| `public_math.py` | a guard set drawn from MATH-500 and GSM8K, graded by a reply's final number |
| `gym_tasks.py` | items from 12 audited Reasoning Gym tasks, 7 to train on and 5 to score on, drawn by seed and graded by the library's own checkers |
| `order_transfer.py` | the second agent's order-log transfer set, with its held-out roster sealed |

## Retrain on a GPU

In the Halo Hopper 1.3.0 image with the pinned release available, choose a fresh
writable output directory outside the checkout. The [rehearsal](results/mit-rehearse-1/README.md)
reproduced the original adapter and configuration byte for byte. The frozen GRPO YAML
header describes the early smoke test. Its digest is part of the experiment record.

```bash
bash competition/state_tracking/train.sh /path/to/new-output-directory
```

## Rebuild the comparison with supervised training

The training pool is saved with its checksums in `results/pool-st-1`, so the comparison of the two training
methods starts from files in the checkout and makes no hosted request.

```bash
# rows for both arms from the saved pool, the last three sets held out for validation
POOL=competition/state_tracking/results/pool-st-1
python -m competition.state_tracking.pool --items $POOL/train_items.jsonl \
    --source plain $POOL/train_items.jsonl $POOL/replies.jsonl --out grpo_rows.jsonl --validation-sets 3
python -m competition.state_tracking.pool --items $POOL/train_items.jsonl \
    --source plain $POOL/train_items.jsonl $POOL/replies.jsonl --out sft_rows.jsonl --validation-sets 3 --supervised
```

Training and scoring run in the Halo image. The header of each YAML file gives the direct Halo commands:
`inkling2-mini-offline-grpo-lora.yaml` for the RL adapter, one epoch, and `inkling2-mini-sft-lora.yaml` for the
supervised one, which we ran with `--num_train_epochs=4` and with its labels rewritten by `reply_labels.py`, so
that it takes about as many optimizer steps and trains the reasoning as well as the answer. Both arms are
needed to reproduce the comparison. On Modal, with the row files first copied to the volume:

```bash
for f in grpo_rows.jsonl grpo_rows.jsonl.validation sft_rows.jsonl sft_rows.jsonl.validation; do
    modal volume put halo-runs $f /state_tracking/data/$f
done
modal run -m competition.state_tracking.modal_app::dataset --rows grpo_rows.jsonl --name pool1_grpo
modal run -m competition.state_tracking.modal_app::dataset --rows sft_rows.jsonl --name pool1_sft --kind sft
modal run -m competition.state_tracking.modal_app::train --dataset pool1_grpo --run e-grpo-1
modal run -m competition.state_tracking.modal_app::train --dataset pool1_sft --run e-sft-2 --kind sft \
    --overrides "--num_train_epochs=4"
```

Scoring takes the release at its pinned revision, `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, as `--model`:

```bash
python -m competition.state_tracking.evaluate --split dev --model SNAPSHOT --out OUT/release --seeds 0
python -m competition.state_tracking.evaluate --split dev --model SNAPSHOT --out OUT/e-grpo-1 --seeds 0 \
    --adapter ADAPTER_DIR
python -m competition.state_tracking.compare --first OUT/release --second OUT/e-grpo-1
```

`evaluate.py` takes about a minute a reply for the release on one H200, so its default of 60 items and three
seeds is about three and a half hours. `--n-sets 1 --seeds 0` is six items.

To collect a pool again from a hosted endpoint, `results/pool-st-1/design.md` has the settings:

```bash
python -m competition.state_tracking.generator --split train --n-sets 50 --out train_items.jsonl
python -m competition.role_conflict.replies --items train_items.jsonl --out replies.jsonl \
    --seeds 0 1 2 3 4 5 6 7 --retry-rate-limits-only --base-url https://openrouter.ai/api/v1 \
    --model thinkingmachines/inkling-2-mini --max-tokens 1536 --temperature 0.7 \
    --extra-body '{"reasoning_effort": "minimal", "provider": {"order": ["primeintellect/fp4"], "allow_fallbacks": false}}'
```

## Results

The study folders link to their designs, evidence and limitations. Several analyses reuse
the same replies. Count the repeated development runs once.

| Folder | What it holds |
|---|---|
| `probe-st-1`, `probe-st-2` | the untrained release: direct answers against reasoning, the spread of reply lengths, direct answers on chains of 1 to 12 steps, and reasoning at 24 and 48 steps |
| `smoke-st-1` | ten steps of the offline GRPO recipe, to learn that it runs on this model |
| `pool-st-1` | the training pool and the rows built from it |
| `e-grpo-1`, `e-sft-2`, `compact-st-1` | the training runs |
| `dev-eval-1` | five models on one development roster, the release at a lower effort, and the release and the RL adapter at three sampling seeds |
| `heldout-1` | [held-out comparison](results/heldout-1/README.md), including missing replies and a local scoring script |
| `silent-rl-1` | RL and supervised training on direct answers, scored on development chains with no reasoning |
| `effort-screen-2` | the release at effort 0.02 on the development roster |
| `math-guard-1` | the adapter against the release on 50 public math problems at default effort |
| `gym-probe-1`, `gym-probe-2` | the hosted release on Reasoning Gym tasks at default and at easier settings: which tasks it can do, and their budgets |
| `gym-audit` | the library's answer keys checked against independent solvers, and the tasks dropped for it |
| `paired-dev-1` | [same-job repeat](results/paired-dev-1/README.md) of the release and trained adapter at three sampling seeds |
| `rank-direction-1` | [reward assignment experiment](results/rank-direction-1/README.md) with short-first, shuffled and long-first rewards |
| `dev-budget-frontier` | [accuracy under token budgets](results/dev-budget-frontier/README.md) from saved replies |
| `written-updates` | [numbers visible in each step](results/written-updates/README.md) and the limits of that check |
| `mit-length-1` | [longer lists](results/mit-length-1/README.md) where the adapter lost one answer |
| `mit-rehearse-1` | [clean retraining check](results/mit-rehearse-1/README.md) and six replies compared across platforms |
| `weight-edit-1` | [exploratory adapter scaling](results/weight-edit-1/README.md) and the failed targeted edit |
| `gym-transfer-1` | [blind collection](results/gym-transfer-1/launch.md) on 120 questions from twelve audited tasks, graded in `readout.json` |
| `loop-passes-1` | a registered design, not yet run: the research checkpoint at one, three and five passes on the same questions |

The 100 general controls for these adapters are in `competition/role_conflict/results/general-controls-1`.

```bash
python -m pytest competition/state_tracking -q
```
