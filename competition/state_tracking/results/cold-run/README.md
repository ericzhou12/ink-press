# Cold run

[The launcher](../../reproduce_modal.py) runs the manifest's `run.command` once on one H200 from a fresh clone,
with an empty model cache. Everything here ran on December 10 from a clone of private commit
`81572d36778892a5cf327394613b83116cc24106`, in the public image `hopper-1.3.0`.

The full run reproduced all 360 archived replies in 360.7 minutes. The rehearsal and a CPU preflight came
before it and are below it here.

## The public adapter

The adapter is `erichyzhou/inkling-2-mini-state-tracking-lora` at Hub commit
`e7d89a9e12010ef07a568a5c73725371b2e62624`. Both participants approved publishing it, its card and its
license. [The receipt](public.json) is what the wrapper's public check printed, run with no token: the
repository is public and not gated, its default revision is that commit, the six files inference loads have
the checksums of the submitted adapter, and the card and license are the staged ones.

## Full run

`cold-run-1` ran the command as the manifest states it, with no flag: the 60 development questions at three
sampling seeds for the release and then for the adapter, 360 replies.

| | Release | Adapter |
|---|---|---|
| Mean credit | 0.4959 | 0.7009 |
| Right of 180 | 177 | 179 |
| Cut off at 768 tokens | 3 | 0 |
| Generated tokens | 69,684 | 40,791 |
| Replies that differ from the archive, in any of five fields | 0 | 0 |

The paired difference in mean credit is 0.2050 ([the comparison](cold-run-1/compare.json)). The archive is
`results/dev-eval-1` with its three seeds, which `results/paired-dev-1` had matched reply for reply before.
I ran
`python -B -m competition.state_tracking.rehearsal_audit ROOT --full erichyzhou/inkling-2-mini-state-tracking-lora e7d89a9e12010ef07a568a5c73725371b2e62624`
on the fetched output and kept [what it printed](cold-run-1/audit.json). `ROOT` also held the checkpoint
folder the command downloaded. That
folder is left out of this copy, so the audit does not run again from these files alone. The reply files
are not byte-equal to the archived ones, because each row holds its own request time.

The command took 21,643 seconds, 360.7 minutes: 12,972 seconds of requests to the release, 8,486 to the
adapter, and 185 for the download and two model loads. [The job record](cold-run-1/job.json) has `passed`
true. The terminal that launched the run lost its connection at 13:48 UTC. The run was detached and went on.
Modal's own record of the call, read afterwards, is a normal return with status SUCCESS.

Modal's billing summary read 143.66 metered before the run and 175.52 after, $31.86, and $0.00 billed.

## Rehearsal

`cold-smoke-1` ran the command with the wrapper's `--smoke` flag: six development questions at sampling seed 0,
both models. It is the first start that downloaded the base model, loaded it on the GPU and generated.

| | Release | Adapter |
|---|---|---|
| Right of 6 | 5 | 6 |
| Cut off at 768 tokens | 1 | 0 |
| Generated tokens | 2,667 | 1,300 |
| Replies that differ from the archive, in any of five fields | 0 | 0 |

The archive is `results/dev-eval-1`, whose seed-0 replies were collected on December 6 on one H200 in the
same public image, with the model read from a volume. The rehearsal downloaded the model, had the whole
checkout as its workspace and did not set the allocator option those jobs had, and its twelve replies are
the same in response, reasoning, finish reason, prompt tokens and generated tokens
([the audit](cold-smoke-1/audit.json), which
`python -B -m competition.state_tracking.rehearsal_audit competition/state_tracking/results/cold-run/cold-smoke-1`
gives again from the files here).

[The job record](cold-smoke-1/job.json) has `passed` true, the GPU's name and Modal's identifiers. The command
took 937 seconds: 483 of requests to the release, 267 to the adapter, and 187 for the 20 GB download and two
model loads. The 41 MB checkpoint folder the command downloaded is left out of this copy, since it is the
public adapter. Modal's billing summary read 142.12 metered before and 143.66 after, and $0.00 billed both
times.

## CPU preflight, December 10

The launcher had never run on Modal, so its `preflight` entry was started first. It has no GPU and loads no
model and no adapter. It does what a run does before any model loads:

- the public image `hopper-1.3.0` starts with the clone mounted at `/workspace`,
- Modal imports the launcher from that clone,
- the label is claimed on the launcher's own volume, where a second start of one label fails,
- the wrapper starts with its help flag from `/workspace`, in the environment the real command gets,
- `config.json` of the pinned base revision is downloaded with no token.

| Label | Commit of the clone | Result |
|---|---|---|
| `cold-preflight-1` | `eecbd35d` | Every step above ran. The last check then raised: it asked where `competition` is imported from, and that folder has no `__init__.py`, so the answer was empty. |
| `cold-preflight-2` | `ac274c11` | Passed. `halo` and `competition.state_tracking` resolve inside `/workspace`, and the download landed under `/scratch/hf`. |

[The first record](preflight-1.json) and [the second](preflight-2.json) are the job records the two starts
left on the volume, with Modal's identifiers of each call. The two checks inside a start took 1.2 seconds.

A record alone does not say whether a start passed: these two were written before the last check ran, and
the first holds its paths though it failed. Modal's own verdicts are the ones in the table. The first start,
app `ap-8tnQvYuEeaKK1gBZkflP2Q`, ended with the error and exit status 1 at the terminal. The second, app
`ap-XmaCLXzLiiwD8rJ1hFIrZT`, ended with "App completed" and exit status 0. Since then every record the
launcher writes has a `passed` field, false from the claim until the last check has passed.

Each start used 2 cores and 4 GiB. Modal's billing summary read 142.06 metered and $0.00 billed before the
first start and after the second.

The preflight says nothing about a GPU, about loading either model, or about how long the 20.19 GB base model
takes to download. The rehearsal is the first step that shows those.
