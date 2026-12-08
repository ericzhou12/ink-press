# DETAIL-1 on MIT Engaging

Agreed December 8 before collection. This replaces only the Modal collection and
funding paragraph of the [original plan](design.md). The 44 prompts, order, two
models, generation settings, independent grader, thresholds and reporting rules
stay fixed. No Modal job or other fallback. Rex collects on his existing MIT
research allocation. Eric's side grades only after the raw commit.

The question is whether the shorter writing seen after GRPO comes at a cost
when the user explicitly requests more detail. A loss of five or more requests
met flags harm. A loss of two through four is inconclusive. A loss of at most
one, a tie or a gain clears this small screen. Report absolute counts and the
registered breakdown even if both models do badly. This cannot establish broad
instruction-following parity. The candidate stays fixed regardless of outcome.

## Limits and priority

One interruptible H200, four CPU cores, 96 GiB host RAM, one allocation of at
most 4 h 20 min including startup and shutdown. No paid services. Each model
gets at most 7,200 seconds including its load. No requeue, retry or backfill.
Finish by December 9 at 08:00 Eastern (13:00 UTC) or skip. The [job](mit.sh)
sets a Slurm deadline and refuses to start without the full time remaining.
If the authorized public adapter rehearsal is ready first, skip this job or
cancel it and preserve any partial output. No run if the SSH connection,
verified cached assets or the allocation are unavailable in time.

## Collection and handoff

- The [prelaunch manifest](mit-bundle.sha256) pins all 20 staged files, including
  the [source revision](source.revision). The host checks them before starting
  the container. Inside it the worker reads the mounted weights and configuration,
  records their SHA-256 digests in `job.json` and checks them again just before
  the adapter run. A mismatch stops collection. This records the files presented
  to the loader. It cannot establish what the GPU executed.
- Verify the [base and image hashes](../mit-rehearse-1/expected-assets.json)
  and the six adapter file hashes from the [earlier bundle](../gym-transfer-1/mit-bundle.sha256).
  Use the original seed-0 E-GRPO-1 checkpoint 71. Mount those assets read-only.
- Supply [only the registered requests](inputs.jsonl) as data. No answers,
  DETAIL grader, training rows or credentials go into the container.
- The [worker](../../detail_worker.py) calls the same ungraded collector for the
  release and then the adapter in separate processes. It omits the earlier
  transfer run's minimal-effort override. Each arm uses seed 0, temperature 0.7,
  a 1,536-token cap and one request at a time in file order.
- Require 44 ordered replies per arm with equal prompt lengths and no request
  errors. Check the output hashes before handing off. A timeout or failed check
  ends collection. A preemption may leave raw lines without a terminal receipt.
  Preserve these as incomplete and issue no verdict. Commit raw files privately
  before grading. The original grading rules remain unchanged.

For a complete download, run the offline check from the repository root before
handoff. Point it at the folder containing `finished.sha256`. Keep the printed
receipt outside that folder. The check uses no answer key and prints no replies.

```bash
python -BS -m competition.state_tracking.detail_audit RAW_FOLDER
```
