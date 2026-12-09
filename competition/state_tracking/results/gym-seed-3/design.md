# How much does transfer vary across three GRPO training seeds?

Registered December 9 before collecting the seed 3 arm. This is a descriptive follow-up
on **reused** [Gym inputs](../gym-transfer-1/inputs.jsonl). We know the primary scores for
the release (95), supervised checkpoint (98), candidate (95) and seed 2 (99) out of 100.
The candidate missed the [supervised comparison](../gym-sft-1/design.md) by one answer
beyond the permitted loss. That result and the candidate both stand regardless of seed 3.
The seed 2 arm was originally collected for a [different contrast](../reward-transfer-1/design.md).

## One new arm

Use only the existing seed 3 [checkpoint at update 71](../seed-stability-1/raw/replication/checkpoint.json).
Rex collects once on one interruptible MIT H200, four CPUs, 96 GiB, at most 3 hours 30 minutes.
Finish by December 9 at 17:00 Eastern. The public rehearsal takes precedence. No commercial
fallback, training, retry, requeue, replacement or backfill. Skip if the original weights or time
are unavailable. Preserve incomplete results ungraded.

Use the original 120 requests in file order, SHA-256
`993a4fecfb4c37402c41406dc389ddb68f84821e6f0ba8860c30ae1920cc4d48`.
Use the same Hopper 1.3.0 image, Inkling 2 Mini release fcd43a42, default passes, minimal
effort, temperature 0.7, decoding seed 0, one at a time, 1,536 generated tokens including
reasoning. The collector receives no answers. Require all 120 replies in order with no failed
request, one attempt and the same prompt lengths as the four archived arms. The shared digest
of each ID, a space, prompt token count and LF in order is
`4f45b563008e3c1a807c0ea238dcd9a7a2551c3d5bf69ee235285cf95dc1c80d`.

## Readout fixed in advance

Seal the ungraded archive and publish only its digests and the necessary final-response fields
to the private work branch before Eric's independent grading. Use the existing Gym full-credit
normal-stop rule. Preserve the archived labels for other arms. Give all five arms side by side
on the 100 primary prompts and separately on the 20 controls (course_schedule and rotten_oranges).
Show correct, cutoffs, incorrect normal stops and mean generated tokens including failures.
Report token means on the intersection correct for all five, with its denominator. Show each
GRPO seed's paired gains and losses relative to SFT, separating cutoff rescues from normal stops.
Show the range across GRPO seeds and the individual task differences. Do not pool the replies,
change the checkpoint, or declare a new winner by averaging across seeds.

The question is whether shorter outputs and the observed accuracy tradeoff recur on these
same tasks. Three runs on one training pool, one supervised baseline and one decoding seed
cannot separate all sources of variation. This is neither an independent transfer test nor
a formal estimate of the population effect of an algorithm.
