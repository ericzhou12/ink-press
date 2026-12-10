# Cold run

[The launcher](../../reproduce_modal.py) runs the manifest's `run.command` once on one H200 from a fresh clone,
with an empty model cache. The full run and its six-question rehearsal have not been started. Both need the
adapter to be public, because the command downloads it with no token.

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
