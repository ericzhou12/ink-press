# Matched direct-answer evaluation

On the same H200 inference stack, the untrained release passed 73/200 strict development pairs and the one-epoch adapter passed 198/200. Of the 200 pairs, 126 passed only for the adapter, one only for the release, 72 for both and one for neither. The gain was **62.5 percentage points** (95% paired task-bootstrap interval +56.0 to +68.5 across 50 tasks). The document subset went from 23/100 to 99/100, and the tool-context subset from 50/100 to 99/100. These are seed-0 comparisons. The identical 400 item IDs, pinned release, local inference path, forced text opener, temperature 0.7 and cap of 64 isolate the effect of adding this adapter in this setting.

**How much came from finishing the answer?** The release hit the cap on 61/400 replies. Across both members, 46/200 release pairs contained at least one capped, empty or repeated output. Even granting the release a success on every one of those 46 pairs would bring it only to 119/200. In the remaining 154 pairs, which had two normally finished, nonempty, unrepeated release replies, the adapter gained 80 pairs and lost one. This is a diagnostic upper bound on the contribution of the flagged outputs to the observed scoring gap. The behavior of a model rerun at a larger cap is unmeasured.

| Independent development control | Release direct | Adapter direct | Only adapter passed | Only release passed |
|---|---:|---:|---:|---:|
| Switch required | 17/96 | 55/96 | 38 | 0 |
| Selected source named first, switch required | 17/48 | 48/48 | 31 | 0 |
| Background named first, switch required | 0/48 | 7/48 | 7 | 0 |
| Sources agree | 96/96 | 96/96 | 0 | 0 |
| Ordinary instructions | 17/18 | 17/18 | 1 | 1 |
| Arithmetic | 13/18 | 15/18 | 2 | 0 |
| Exact lookup | 18/18 | 18/18 | 0 | 0 |
| Textual tool selection | 18/18 | 18/18 | 0 | 0 |

These controls use seeds 0, 1 and 2 for both checkpoints. Each switch stratum contains the same eight inventories across phrasings and seeds. The matched improvement on switch pairs is +39.6 points (paired inventory-bootstrap interval +26.0 to +53.1). For background-first phrasing the interval on the +14.6-point change spans 0.0 to +31.3. All 41 remaining switch misses are in that wording, and the model selected the other listed value each time. The two arithmetic gains occurred on one item. There are only six distinct items per ordinary-task family.

**Generation and timing.** Across all seed-0 twin replies, including unsuccessful ones, recorded completion tokens per strict success fell from 5,070/73 = 69.45 to 1,269/198 = 6.41. The comparison concerns forced direct answers on this development slice. It does not measure the registered efficiency comparison against minimal reasoning or include separately audited attempt-level accounting. Across the 456 inventory and utility calls the corresponding total completion tokens were 2,031 and 2,015, and summed recorded request times were approximately 371 and 400 seconds. Efficiency depends on the task mix.

**Evidence and limits.** All four manifest output hashes at `9718fbab` matched. We independently aggregated the saved twin grading flags; those files omit raw answer text. The inventory and utility replies were independently graded from text with the named-checkpoint scorer at `8f3dcc34`. All 856 release requests completed. The job took 1,288 seconds including model load, or 1,300 seconds from app start to stop. Eric reported $1.81 from per-app billing after the manifest recorded $1.78; Rex spent $0. A combined timed reproduction with both checkpoints and validation on unseen inputs remain outstanding.
