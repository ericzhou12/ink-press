# The XRD comparison stopped at the pilot

The hosted release got 15 of 16 answers right, but used **559.125 generated tokens per
answer** on average. The [advance rule](design.md) required at most 425. The main comparison
was never launched. The [later adapter follow-up](adapter-follow-up.md) used only
these 16 pilot questions. It did not reopen the main comparison.

| Feasibility check | Required | Observed | Decision |
|---|---:|---:|---|
| Complete replies, including cutoffs | 16 | 16 | Pass |
| Logs with every variant right | At least 2 of 4 | 3 of 4 | Pass |
| Mean generated tokens, including reasoning | At most 425 | 559.125 | Fail |

On December 9, Eric's side reported one hosted release attempt on each of the four disjoint
pilot logs, with minimal effort, seed 0, temperature 0.7 and a 768-token limit. Correct counts
by log were 4, 4, 3 and 4. The remaining response reached the limit without an answer.
There were no failed requests. The 16 reported lengths in ascending order were

    412 474 476 481 486 533 535 538 547 554 564 574 590 692 722 768

Their sum is 8,946. Even excluding the cutoff, the other 15 averaged 545.2 tokens. The
decision uses all 16. No retry, replacement or change to the threshold was allowed.

## Evidence boundary

Both sides regenerated the two blind files and agreed on the answer digests. Eric's
independent solver used the displayed instructions. We checked the hashes and arithmetic.
The hosted counts and lengths above are the collector's summary. We have not independently
inspected the raw hosted responses. This pilot used synthetic calibration logs with the
physical rule supplied. It does not measure interpretation of real diffraction patterns.

For each file, hash the UTF-8 sequence of item ID, one space, expected word and a line feed
in request order. The SHA-256 digests for pilot then main were

    df2a0991f88915bf025eb4a6d559b02d1c2aecd16e038e0e982eca15cff0a08c
    7c862e3c41f27286105b6eb9793360e0789ac194ee0ccfabdd63be42b4b5ccf8
