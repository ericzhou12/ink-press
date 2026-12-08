# Collection record

Submitted December 7 ET. CPU staging job 32152268 fetches the public checkpoint and verifies its pinned files using the revision of varloop_collect.py in 2549af43. The H200 job 32152517 depends on successful staging. It runs on MIT for at most 90 minutes with no requeue. No inference results at registration. This arm uses the same pinned container as the reward comparison, a different model and no adapter.

Require a completed run file with the checked routes, 48 ordered IDs at each of the three depths, matching prompt hashes and valid output digests. The independent grader reconstructs the matched panel only after the complete private archive is pushed. An incomplete run has no score.

## Blind validation

CPU staging completed in 5 minutes 19 seconds with all snapshot digests verified. That check says nothing about inference. The [archive validator](../../loop_rewrite_audit.py) checks that each question was tokenized identically at every depth. The [offline test](../../test_loop_rewrite_audit.py) reconstructs the common 95-token prefix, the two tokens for each of ten symbols, and three closing and opening tokens from the pinned tokenizer. Each prompt has 118 tokens. Hash the little-endian signed 64-bit token IDs, then hash the ordered lines of item ID, token digest and length separated by single spaces, each including its final newline. The reference SHA-256 is `7e323d9f133127f3f8a64bf83d194c1be204acd07263a517330e4413ca6cfbf9`.

Run `python -BS -m competition.state_tracking.loop_rewrite_audit "$RAW"` from the repository root on the terminal folder. Check all three physical-layer and cache traces against the requested schedules. A valid archive may contain wrong answers, malformed responses or cutoffs. The validator does not score them. Inspect any generated IDs outside the tokenizer's 200,058 entries before handoff, since the [model head](../../../../agent-docs/models/inkling2.md) has padding.
