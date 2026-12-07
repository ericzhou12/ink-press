# Why the detached runs could still stop

**For future jobs, submit the remote function directly with `modal run --detach` or
use `.spawn()` in a detached app and save its call ID.** Keep the entire job on the
worker, including the writes needed to recover its outputs. Do not depend on a local
entrypoint to perform later stages after disconnect. A separate check of the output
files is still needed to establish completion.

## Evidence from the two interrupted studies

Both [CRUX-O-1](../crux-o-1/README.md) and [SHUFFLE-1](../shuffle-1/README.md)
started detached apps. Their local entrypoints each invoked `collect.remote(...)`.
All five workers received cancellation signals before their time limits. Comparing
the signal timestamps to the local power log shows that every signal arrived during
sleep, before the client next woke. The table measures from the most recent transition
into sleep, including transitions back to sleep after a brief background wake.

| Study | Workers | Seconds from sleep to remote cancellation |
|---|---|---|
| CRUX-O-1 | Release, GRPO, supervised | 38, 3, 3 |
| SHUFFLE-1 | Permuted rewards, original rewards | 54, 49 |

The first episode included a brief background wake just before the cancellations.
The preceding sleep lasted 84 seconds, followed by six seconds of background wake.
The GRPO and supervised signals came three seconds after the machine returned to
sleep. A power transition cannot tell us the last successful network poll. The command clients later reported a remote cancellation
error. They had survived long enough to receive it.

## Why launch style matters

[Modal's app guide](https://modal.com/docs/guide/apps) describes how detaching keeps
the app alive. Its [invocation guide](https://modal.com/docs/guide/function-invocation-methods)
separately describes the lifetime of individual calls. Synchronous calls can be
cancelled within two minutes of losing the caller. An asynchronous submission survives
the caller exiting.

In the installed Modal 1.7.0 client, `modal/cli/run.py` lines 278–282 use
`function.spawn(...).get()` for a directly invoked detached function. Lines 353–389
execute a local entrypoint as written. In `modal/_functions.py`, lines 2019–2041
submit synchronous calls and lines 2249–2274 submit asynchronous calls. This distinction
also explains why waiting locally for the result of a spawned call is compatible with
a durable submission.

Together, the timing and invocation mode make a caller disconnect plausible. The
logs do not identify the initiator, show a fixed ten-minute limit, or prove that
sleep caused the failures. An independent CPU-only disconnect check could test
the two launch paths without running a model. Neither closed study is reopened.

## Controlled disconnect on December 7

One pair of detached, CPU-only apps reproduced the difference. Both started the
same worker, which printed its label immediately and then every 30 seconds through
210 seconds. After receiving the first line from each worker, the test terminated
only its own two local command processes. The remote apps received no stop requests
from the test. Each worker had one CPU, at most 1 GiB of memory, a 90-second startup
limit, a 240-second execution limit, one container and zero configured retries.

| How the detached app submitted its worker | Last tick | Outcome |
|---|---:|---|
| Local entrypoint calling `worker.remote("sync")` | 120 s | Cancellation signal about 128 s after the first tick |
| Direct function via `modal run --detach probe.py::worker --arm async` | 210 s | Completed successfully |

The [receipts](disconnect.json) include the client exit times, remote event times
and call counts. The workspace meter increased by $0.01, covered by credits.
This checks the launch path under abrupt client exit once. Sleep, a network
interruption and an abrupt process exit can differ. The result supports the
disconnect hypothesis for the earlier jobs without proving what caused them.
