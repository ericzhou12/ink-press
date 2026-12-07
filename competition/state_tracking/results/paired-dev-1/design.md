# PAIRED-DEV-1

Registered December 7 before launch. The prior [three-seed evaluation](../dev-eval-1/seeds-1-2.md)
used four jobs. This measures both models within one job. It repeats the selected development
roster and a single trained adapter. It adds no independent test items or training seeds.

## Measurement

Use the Halo Hopper 1.3.0 image and one H200. Run the release at fcd43a42, then the same
release with e-grpo-1 checkpoint 71. The [worker](../../paired_modal.py) pins both adapter
files and the exact 60 questions. For each model use development item seed 0, 10 sets,
sampling seeds 0, 1 and 2, minimal effort, temperature 0.7, cap 768, one request at a time.
A local replay with existing data checks the path before launch and contributes no results.

Run from the private checkout with a clean tree.

```bash
modal run --detach -m competition.state_tracking.paired_modal::measure --revision "$(git rev-parse HEAD)"
```

The worker uses one local call to the paired evaluator. Outputs go to a fresh directory
`state_tracking/evals/paired-dev-1` on the volume. Preserve the raw replies and their
checksums before inspecting the generated scores. The earlier jobs remain separate. Require
all 180 distinct planned item and seed pairs, zero request errors and identical inputs and
settings. A cut-off counts as a wrong answer. Report any incompleteness without filling gaps,
relaunching or substituting another run.

## Analysis

Use this measurement for the same-job result regardless of its direction. Report credit,
correct counts, cut-offs, generated tokens and elapsed generation time overall and for every
seed. Use the existing paired credit interval, resampling whole sets with their seeds together.
Report gains and losses separately. Compare each matched reply to the previous collection on
response text, reasoning, finish reason and token counts. Exact repetition adds no new independent
evidence. Differences alone do not prove independence. Runtime is descriptive given fixed model order.

## Resources

Rex's Modal credits only. The earlier generation times sum to about 21,109 seconds. The new
execution limit is 29,000 seconds, startup limit 420 seconds, one container, zero configured
retries and a two-second idle window. At $4.99 per H200 hour plus up to four CPUs at $0.0473
and 64 GiB at $0.008 per hour, 29,422 seconds cost under $46.52. Reserve $50 including
overhead. The worker refuses to overwrite a prior start marker or output directory.
