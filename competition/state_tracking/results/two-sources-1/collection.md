# Two starting counts • collection record

Both models completed all 80 requests on December 9. The worker took 11,821 seconds on
one H200. The app stopped at 10:50 UTC. The first observed meter after it stopped was
$17.45 against the $26 reservation on Rex’s Modal grant. The account showed $0 billed.
Metering can lag.

The [receipt](receipt.json) records the collector revision and the hashes of the original
files, the registered input and the two grading files. Before scoring, we checked the
worker’s terminal checksums, the order and identity of the paired prompts, the token
lengths of those prompts and the time limits. The final fields in
[release](grader/release.jsonl) and [GRPO](grader/grpo.jsonl) matched a fresh extraction
from the private originals byte for byte. No prompts, reasoning traces or answer key are
included in that handoff. See the [handoff procedure](../ifeval-1/collection.md).

The [design](design.md) counts ten programs as the independent units. Its 80 questions
include four deliberate variations of each query. The [arithmetic audit](sensitivity.md)
explains why a difference between query types cannot isolate the effect of a second
starting count. All ten programs remain in the comparison.
