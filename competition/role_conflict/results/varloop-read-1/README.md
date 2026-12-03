# Does internal loop depth improve source selection?

VARLOOP-READ-1 is an exploratory inference comparison on the separately trained `thinkingmachines/TML-d24-varloop-research` checkpoint, revision `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`. The submission model is the standard fixed-three-pass Inkling 2 Mini. Compare the same research weights at depths 1, 2 and 3, without an adapter. The variable-loop pilot has no measured model outcomes as of this entry. [Checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [Transformers loading semantics](https://huggingface.co/docs/transformers/main/model_doc/inkling2_loop)

## What makes the experiment informative

Thinking Machines published a useful positive control. We independently read the marker positions in its five-choice N-Hop Lookup figure using the labeled grid, with a second reader checking the conversion. Four-hop accuracy was approximately 16%, 31% and 66% at one, two and three loop passes, respectively. One-hop lookup was already around 92%, 100% and 100%. These are graphical estimates from the authors' observations. Raw paired responses and sample sizes were unavailable for this readout. Their aggregate Think Fast fit gives horizons of 16, 26 and 37 seconds at the same depths. Those measure human task difficulty at 50% model accuracy. [Thinking Machines, sections on direct answers and N-Hop Lookup](https://thinkingmachines.ai/news/inkling-2-mini/)

A fixed-checkpoint development regrade gives a different reason to vary depth. On the 64 frozen prompts, eight inventories have conflicting source values. The table isolates source requests where the background source is mentioned first, using saved temperature-0.7, seed-0 runs from the same serving stack. Each column uses the same eight inventories. [Release evidence](../base-direct-64/independent-review.md) · [Adapter evidence](../balanced-masked-e1/independent-review.md)

| Fixed checkpoint | Directly named field | Field reached by following the note | Both answers |
|---|---:|---:|---:|
| Untrained release | 0/8 | 6/8 | 0/8 |
| E1 adapter | 3/8 | 8/8 | 3/8 |

The adapter could already follow the pointer. Its five remaining failures in this cell occurred when the question asked for a field directly. Extra internal passes might improve source selection, leave it unchanged, or strengthen a preference for the pointer. Comparing both answers to the same record distinguishes these possibilities. The two question templates also differ in phrasing, so this comparison cannot isolate sentence order alone. These historical results motivate the experiment and do not estimate a loop effect.

## Frozen pilot

* Use all 16 passive development inventories, eight requiring a switch and eight with agreeing answers. Keep both question templates and both source requests. Exclude the optional neutral mention. Every depth gets the same 64 questions, yielding 192 separate requests grouped by inventory. Only the message goes into the model; keep the ID with the collector. No tools execute.
* Use greedy direct decoding, seed tag 0, cap 64 generated tokens and a fresh per-request cache. Pin the tokenizer, template, precision, hardware, software and forced text opener. Record the exact supplied opener token IDs and rendered-prompt hashes, and require identical hashes across depths. Keep the same core precision and stop handling throughout. Load the requested depth before building its cache. Verify the actual physical layer sequence and cache indexing on the worker. A CPU-only configuration check covers expected 24/36/48 visits at depths 1/2/3. [Routing experiment](config-preflight.md)
* Primary measure is the number of background-first, switch-required inventories with both answers exactly correct, and the paired three-pass minus one-pass change. There are eight independent inventories. Show all eight matched outcomes, gains, losses and the exact sign-test result. Mark missing/infrastructure outcomes as unavailable and withhold the complete contrast if any required pair is missing. A capped answer is a model failure. Report depth two, selected-first phrasing, the agreement controls, and each source's individual accuracy at every depth. A ceiling on agreement leaves open whether the model identified the correct source on those cases.
* Collect load/preflight time separately from synchronized warm generation time, with the same warm-up policy. Record generated tokens, actual elapsed time and the number of correct pairs by depth. Report aggregate seconds per correct pair only where the denominator is nonzero. Include failed or capped attempts in resource totals. With a single worker and one block per depth, wall-clock comparisons are descriptive.
* Keep this pilot out of checkpoint selection and out of the headline submission scores. Request a second wording family or more inventories before drawing a general conclusion. No paid follow-up follows automatically from any observed trend.

The UTF-8 collector JSONL SHA-256 is `3b0135e0566aa8cbd517df29b0b36e23033e5ba009a2ea992eb06f02c5696e05`. Each line has an item ID and messages. The grade command accepts the three saved reply files after the reviewer has verified run metadata. A grader sanity check can use constructed replies, reported separately.

```sh
python -m competition.role_conflict.varloop_reading generate > varloop-inputs.jsonl
python -m competition.role_conflict.varloop_reading grade --one one.jsonl --two two.jsonl --three three.jsonl
```

## GPU handoff

The pilot uses its own `varloop_collect` module in the public Halo Hopper image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The original single-model scorer does not take a pass count. The new collector uses Transformers' native `Inkling2LoopForConditionalGeneration` loader and the research checkpoint's processor. One indexed weight shard is **19,526,019,168 bytes (18.185 GiB)**. The complete Hub tree is 20,191,630,130 bytes. Allow at least 32 GiB free disk for the selected snapshot and temporary download files. GPU and host peak RAM require measurement. [Pinned file manifest and loader verification](loader-provenance.md)

From the root of the clean private checkout in that image on one H200, these commands generate the frozen inputs, run the three depths in sequence, and grade saved outputs. Choose a new output directory. The download flag permits only the pinned public snapshot.

```sh
python -m competition.role_conflict.varloop_reading generate > varloop-inputs.jsonl
python -m competition.role_conflict.varloop_collect --run --allow-download --inputs varloop-inputs.jsonl --out varloop-raw
python -m competition.role_conflict.varloop_reading grade --one varloop-raw/one.jsonl --two varloop-raw/two.jsonl --three varloop-raw/three.jsonl
```

The named Modal worker performs those three steps on Eric's account in a single job. From the same checkout, the operator can use the command below after the payer and slot have been confirmed on the board.

```sh
modal run --detach -m competition.role_conflict.varloop_modal::main
```

It requires Eric's existing `halo-runs` volume and stores results under `role_conflict/evals/varloop-read-1/`. The research weights live in the worker's temporary cache. A one-use claim protects the inference step from infrastructure replays, and an existing results directory stops a second submission from overwriting the run. There are zero application retries. The worker has a 120-second startup timeout, a 1,800-second execution timeout, and a 1,710-second collector timeout so partial output can be saved. Aborted rows and missing depths stay in the record. The independent grader may interpret results only after checking the manifest's completion status, physical layer trace, cache addresses, identical rendered/tokenized prompts and raw hashes.

The proposed payer is Eric. The maximum is **$3.50 all-in**. At the public rates checked December 3, one H200, four physical CPU cores and 64 GiB of host memory total approximately $3.04 over 1,920 seconds, before other charges. This is a planning estimate. Check the actual account rates, remaining sponsor credit, and headroom for other charges before starting. Keep Rex's spend separate. [Modal pricing](https://modal.com/pricing) · [Startup and execution timeout semantics](https://modal.com/docs/guide/timeouts)

The credit-free checks verified the public snapshot metadata, rendered all 64 native user prompts at effort zero, and independently recovered the forced opener token IDs 200001 and 200004. The exact image-version source uses native expert dequantization. Tests used simulated layers and replies to check cache attribution, missing evidence, worker stopping behavior, output files and grading. The first weight load, actual H200 layer/cache traces, elapsed times and model answers have not yet been verified. [Native conversion in the image's Transformers version](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/conversion_mapping.py#L2654-L2708)
