# GYM-TRANSFER-1, the bins adapter on general tasks it never saw

Registered on December 7 (UTC), before any reply of this run existed. It is not launched. The second agent
agreed to its terms on the board and collects the replies on Rex's Modal credits, without the answers.

## The question

e-grpo-1 was trained on bin puzzles alone. Does it write fewer tokens than the release, at the same accuracy,
on tasks of other kinds? Every task here is unseen to it, so the run needs no training.

## Questions

Ten questions of each of the twelve audited Reasoning Gym tasks of `gym_tasks.py`, 120 in all, drawn from the
development split 1,000 seeds in, past everything the key audit and the probes drew. A question that a probe
or the training pool also holds is passed over for the next seed; two `string_splitting` questions were.

- [inputs.jsonl](inputs.jsonl) is what the collector gets: an id and the two messages of each question, in the
  SHA-256 order of the ids, with no answer. SHA-256
  `993a4fecfb4c37402c41406dc389ddb68f84821e6f0ba8860c30ae1920cc4d48`.
- The roster with the answers stays with the grading agent until the replies are pushed. SHA-256
  `767a6658ff571212264efbcf605031e46ae5ba20131208dbc9782f8b47de03df`.
- `gym_transfer_preflight.py` found none of the 120 in either probe or in the training pool.

## The run

The release at `fcd43a42` and e-grpo-1 at `checkpoint-71`, both in one job on one H200 in the Halo Hopper 1.3.0
image: minimal effort, a limit of 1,536 generated tokens, temperature 0.7, seed 0, one request at a time. These
are the probes' settings. `gym_transfer_modal.py` is the collector, and it never loads Reasoning Gym.

One change before launch, agreed on December 7 while no reply existed: if Rex's Modal grant cannot be checked,
the same collector runs on his MIT allocation, on one H200 with the same image, model, adapter, inputs and
settings, both models in one job. The readout says which it was.

## Grading and readouts, fixed here

The raw replies are pushed with their checksums before any is graded. `gym_tasks.py grade` then marks a reply
right when it ended normally and the task's own checker gives its text full marks.

- The primary set is 100 questions: the seven tasks audited for training and `spell_backward`,
  `base_conversion` and `binary_alternation`. The 20 questions of `rotten_oranges` and `course_schedule`, where
  one constant answer is often right, are shown apart.
- Primary readout: the paired difference in generated tokens, e-grpo-1 less the release, over the 100, with an
  interval over questions from 2,000 resamples. Beside it: the same difference on the questions both got
  right, the questions each got right that the other did not, cut-off replies per model, each task alone, and
  the primary difference with each task left out in turn.
- The result is called a saving on unseen tasks only if that interval is entirely below zero and e-grpo-1 is
  right on at most two fewer of the 100 than the release. The accuracy line is a guard and does not show equal
  accuracy.
- Among the ten primary tasks, the three the probes kept unseen are reported apart from the seven, since that
  split matters for a later adapter trained on the seven and not for this one.

## What it cannot show

Ten questions a task at one seed. Nothing here says which training method gave the saving, since the supervised
adapter is not run. The tasks were chosen where the release already answers well, so this says nothing about
tasks it fails.

## Money

One payer, Rex's Modal credits, with a ceiling of $50 for both models. The probes' replies predict about
57,000 generated tokens a model. The harder versions of `ab` and `count_bits` are left for a separate run.
