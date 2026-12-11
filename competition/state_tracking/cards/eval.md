---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo
- state-tracking
- evaluation
configs:
- config_name: default
  data_files:
  - split: development
    path: development.jsonl
  - split: heldout
    path: heldout.jsonl
---

# State-tracking evaluation questions

The questions that score a LoRA adapter for `thinkingmachines/Inkling-2-Mini`, made for the White Circle Halo
Competition, track `ft-inkling`. Team lead: @ericzhou12, with @rexziywbang.

Writeup: WRITEUP_ADDRESS

Code: [ericzhou12/halo, branch `work`](https://github.com/ericzhou12/halo/tree/work/competition/state_tracking)

## What a row is

A row is one question: four bins with counts, twelve updates (add, remove, double, move, copy, swap) and a
question about one bin's count. The bin asked about is always the first of the four in the starting line, and
every answer has two digits. Every answer depends on one starting count, which has to be followed through
the moves, copies and swaps. No question asks for two tracked counts to be combined.

| Field | What it holds |
|---|---|
| `messages` | the system message and the question |
| `expected` | the count that is the right answer |
| `query` | the bin the question asks about |
| `depth` | how many of the twelve updates the answer depends on: 1, 2, 4, 6, 8 or 10 |
| `program` | the starting counts and the updates, from which the answer can be computed again |
| `item_id`, `set_id`, `split`, `family`, `length` | the question's id, its set of six, its split, the task and the number of updates |

There are 60 development questions and 60 held-out ones: ten sets a split, one question a depth in each set.

Send `messages` to the model as they are, and use `program` to compute the answer. The files store every
object with its keys in alphabetical order, so the starting counts of `program` are not in the order the
question lists them. A question rebuilt from `program` names the starting bins in another order in its first
line, on all 120 rows, and is then a prompt no result here used.

## How it was made

`competition/state_tracking/generator.py` in the competition repository draws both files at seed 0. The
evaluation command draws the same questions itself and reads nothing from this repository:

```bash
python -m competition.state_tracking.evaluate --split dev --out OUT --adapter ADAPTER_DIR
```

Its `--expect-sha256` option takes a file's checksum and stops if the generator gives other questions:
`90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf` for the development file and
`40d9c78867e71568f1ed0cbcaa015e6deb07cb993c577c14ac1d966ff9629433` for the held-out one. `--item-seed` draws
new questions of the same kind. `--seeds` sets the sampling seeds of the replies and leaves the questions as
they are.

## How a reply is scored

A right answer earns one less its generated tokens over 768, and nothing below zero. A wrong answer and a reply
cut off at 768 tokens earn nothing. All generated tokens count, the reasoning and the answer.

## What it is kept apart from

The generator's train, development and held-out splits share no bin name and no wording of a step or a
question. The system message is the same in all three. No development question shares more than 3% of its word
5-grams with a training question, and no held-out question more than 0.8%, which is that system message. No
question here repeats the full pattern of a training question's 12 steps, whatever the bins are called and with
the amounts left out.

The pattern of the steps an answer depends on does recur from training: for 19 of the 60 development questions
and 20 of the 60 held-out ones, all but one of them questions whose answer depends on one or two steps. So the
two splits test new wording and new full lists of the same task. They do not test operations the model never
saw.

## Limits

One task with one way of wording each split. The development questions were used while the method was chosen.
The held-out questions were scored once, at one sampling seed, with 10 replies missing, 6 of the release's 60 and 4 of the adapter's 60.
