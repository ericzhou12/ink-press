# XRD-TRANSFER-1 · Which calibrations matter?

This exploratory comparison asks whether reducing written work makes Inkling 2 Mini lose track of
which calibration applied at acquisition. The outcome cannot select a checkpoint or change the main
inventory study. It tests following an explicitly supplied rule in synthetic text. It makes no claim
about identifying materials, reading spectra or scoring on [OpenXRD](https://niaz60.github.io/OpenXRD/).

## Contrast fixed before paired collection

The [generator](../../xrd_panel.py) at 90335d1e creates original logs with five scans on three instruments.
For each queried scan subtract the most recent prior offset for that instrument from its reported
angle. At fixed wavelength and order, smaller corrected 2θ means larger spacing by
[Bragg's law](https://dictionary.iucr.org/Bragg%27s_law). The prompt supplies this relationship.
A second implementation searches backwards and evaluates the sine formula in the tests.

Each of 24 independent logs has four variants. Changing one active offset reverses the correct
direction. A second edit changes a superseded or later offset on the same instrument and leaves the
correct direction unchanged. The edited scan and type of irrelevant offset are crossed, six logs
per cell. Collect in prompt-hash order without labels, group IDs, conversation history or tools.

We rejected an earlier generator before model use. Taking the penultimate offset on each instrument
solved all 96 questions. In the frozen version the same rule gets 52/96. Using raw angles, first or
last offsets, offset ordering alone or the best lookup by edited value each gets 48/96. The best of
196 pairs of fixed ordinal rules gets 62/96, counting ties and missing positions as failures. These
diagnostics cannot rule out every shortcut.

Generate blind files outside the checkout with the module competition.state_tracking.xrd_panel and
--out PATH. Add --pilot for four disjoint logs. SHA-256 values in pilot then main order are

    c608bc6dcb49039f675580a09cd97c4b495091de8b85d9276520658ba4695020
    80c971226365effa6e273e5c3a482f9c74c85e2805b6c56ef8dedf390e4e5abe

## Pilot and collection

Eric's side uses the hosted release once on the 16 pilot prompts, with a ceiling of $0.25 of
OpenRouter credit. Proceed only on complete data, agreement of the independent answer keys,
at least two entire pilot logs solved and at most 425 mean generated tokens including reasoning.
No redraw, retry or adjustment. The pilot assesses feasibility only. Hosted and local inference differ.

If eligible, Rex's side collects the release then checkpoint 71 of e-grpo-1 on one H200 in
hopper-1.3.0. Both arms use seed 0, minimal reasoning effort, temperature 0.7 and at most 768
generated tokens per attempt as in the pilot. The 18,500-second function reserves its last two
minutes for saving. Use up to $35 of Modal grant credit. Start by 09:00 UTC on Dec 9 and end
by 15:30 UTC. A stopped or incomplete run is recorded without filling gaps or issuing a verdict.
Commit the ungraded reply checksums before grading and retain the original records privately.

## Readout

Only a normal stop with exactly the expected uppercase word after stripping surrounding whitespace
counts. A cutoff or malformed reply is wrong. Report both models' counts of completely solved logs
(all four right), paired wins and losses, item accuracy, malformed replies, cutoffs and mean generated
tokens on all attempts. Report the 48 active-edit pairs with both answers correct and the 48
irrelevant-edit pairs with both correct. Merely changing or repeating an answer earns nothing.

Use 10,000 paired percentile bootstrap resamples of 24 logs with replacement, seed 0, carrying
all four variants and both models together. Report 95% intervals for differences in solved proportion
and mean generated tokens (adapter minus release). A useful efficiency signal requires the release
to solve at least 12 logs, the adapter to solve at most one fewer than the release or do better,
a reduction of at least 15% in overall mean generated tokens, and a token difference interval
entirely below zero. Below the release floor the comparison is inconclusive. Otherwise report
which conditions failed. This small, single-seed screen cannot establish equivalence or general
scientific reasoning. Report any decrease in solved logs even if the screen passes.
