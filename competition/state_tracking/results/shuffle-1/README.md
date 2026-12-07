# SHUFFLE-1 ended during training

Both jobs stopped before saving an adapter. Neither generated any development replies.
The experiment cannot tell us whether the reward ranking caused the token savings or
whether another training seed would reproduce them.

| Training arm | Last logged step | Cancellation signal on Dec 7, UTC | Development replies |
|---|---:|---:|---:|
| Shuffled rewards, seed 0 | 19/71 | 03:32:27 | 0/60 |
| Original rewards, seed 1 | 18/71 | 03:32:22 | 0/60 |

Both workers verified the registered input hashes and used the same recipe. Each trainer
reported 2,256 examples. The client logs recorded cancellation signals five seconds apart,
well before the 8,400-second limits. Modal recorded one failed call and zero container errors
per arm. The records do not identify who or what initiated the cancellations.

The [design](design.md) allowed only a final checkpoint and no retries. Both jobs remain
closed. There is no reply file for the scorer. All comparison fields in the [outcome](outcome.json)
are null. Training losses cannot stand in for development scores.

[Launch record](launch.json) · [Shuffled arm](shuffle-1/) · [Second training seed](true-1/)

Each directory contains the original training receipt, a losslessly compressed trainer log,
selected client lines and the relevant Modal status fields. The outcome records SHA-256
digests for each file and for the uncompressed log. The team pushed the evidence at
`2e9f6d89` before recording this outcome.
