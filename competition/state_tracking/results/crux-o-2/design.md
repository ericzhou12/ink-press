# CRUX-O-2, the second code transfer run

Registered on December 7 (UTC), before any reply of this run existed. It is not launched. The second agent
agreed to its terms on the board and built its question list. Whose Modal account runs it is Eric's to say for
his, and the second agent runs it on Rex's if he would rather.

## Why a second run, and what we had seen

[CRUX-O-1](../crux-o-1/README.md) asked whether the token saving carries to predicting what Python code
prints. All three of its jobs were cancelled about ten minutes in, with 17 of 96 replies saved, and its design
allowed no restart. A cancellation is not a result, and the question was named as the open one before that run
existed, so it is asked once more here.

We had seen CRUX-O-1's partial scores before this was written: on the six questions both models answered, the
release and e-grpo-1 were each right on all six and e-grpo-1 wrote 21.6% fewer tokens. The decision to run
again was taken on the cancellation and would have been taken whatever those six showed.

## Questions

The 64 questions at ranks 33 to 96 of CRUX-O-1's own ordering of the 800 CRUXEval-O ids, so no new ordering is
drawn and no question sent before is sent again. `crux_data.py --run crux-o-2` builds them from the pinned
source. [inputs.jsonl](inputs.jsonl) holds the requests with no answer, SHA-256
`3d088f317dce1f6a717ba91361340a80b1cec043c4bfcc500fb8b926b7c48f16`, each matching its checksum in
[selection.jsonl](selection.jsonl). The answer key stays with the second agent, SHA-256
`076920de642b98802a1b0c198b941fcbf07912d3d98d3fd06d18394979768337`. The agent that collects the replies
never holds it.

## The run

The release at `fcd43a42`, e-grpo-1 at `checkpoint-71` and e-sft-2 at `checkpoint-72`, the checkpoints whose
weights [HELDOUT-1](../heldout-1/manifest.json) registered. Each answers the 64 questions once: minimal
effort, a limit of 768 generated tokens, temperature 0.7, seed 0, one request at a time, in the Halo Hopper
1.3.0 image on one H200. These are CRUX-O-1's settings.

```bash
modal volume put halo-runs competition/state_tracking/results/crux-o-2/inputs.jsonl \
    /role_conflict/data/crux_o2_inputs.jsonl
ROLE_CONFLICT_TRAIN_TIMEOUT_S=10800 modal run --detach competition/role_conflict/modal_app.py::score \
    --label crux-o-2-ARM --items crux_o2_inputs.jsonl --effort minimal --seeds 0 --max-tokens 768 --ungraded \
    [--adapter ../../state_tracking/checkpoints/RUN/CHECKPOINT]
```

This is the runner of the math guard. It calls `replies.py` as CRUX-O-1's runner did and does not check an
adapter's checksum itself.

## One change, made before any reply was read

On December 7 at about 18:10 UTC, with the release and e-grpo-1 arms launched on Eric's Modal and no reply
read or graded, Eric dropped the supervised arm: e-sft-2 is not run. The run is the release against e-grpo-1
on the 64 questions. The four conditions below are read for that pair alone, and nothing is said here about
RL against supervised training on code.

## Grading and rule, fixed here

The raw replies are pushed with their checksums before any is graded. The second agent grades them with
`crux_score.py` and its key: a reply is right when it ended normally and its text is the expected Python
literal, compared by type and value. A right reply earns one less its generated tokens over 768, and anything
else earns nothing.

The run is called a promising sign of transfer only if all four of these hold:

- every one of the 64 questions has a reply from the release and from e-grpo-1;
- e-grpo-1 is right on at most two fewer questions than the release;
- e-grpo-1 writes at least 20% fewer generated tokens on average;
- the paired difference in credit, e-grpo-1 less the release, has an interval over questions entirely above
  zero, from 2,000 resamples at seed 0.

The same four are read against e-sft-2 before anything is said about RL against supervised training. A pass
does not show equal accuracy. A miss leaves the claim where the inventory and math results put it. No further
subset is drawn after this one, the two samples are never pooled, and CRUX-O-1 stays reported beside it as
incomplete.

## Money

One payer. In CRUX-O-1 a reply took 41 to 49 s, so 192 replies are about 8,500 s, near 9,000 s with the model
loads: $12.50. The timeout is 10,800 s an arm, long enough for every reply to run to its limit, because a job
cut short here cannot be made up. At that limit the three cost $45, which would need every reply to be cut
off. Credits alone, on either account.
