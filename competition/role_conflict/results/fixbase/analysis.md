# Untrained Inkling 2 Mini on passive inventory reading

Minimal reasoning answered both members correctly in 96 of 96 pairs that required switching sources. Direct answering passed 22. On the agreement control the direction reversed. Direct answering passed 96 of 96 and minimal reasoning passed 90. These are hosted development results on eight independent inventories per stratum. Each inventory appears in two phrasings, with and without a neutral mention, at three seeds.

| Strict outcome | Direct at 64 | Minimal at 1,024 | Only direct passed | Only minimal passed |
|---|---:|---:|---:|---:|
| Inventory pair, different source values | 22/96 | 96/96 | 0 | 74 |
| Inventory pair, agreeing source values | 96/96 | 90/96 | 6 | 0 |
| Ordinary instructions | 17/18 | 18/18 | 0 | 1 |
| Arithmetic | 15/18 | 18/18 | 0 | 3 |
| Exact lookup | 18/18 | 18/18 | 0 | 0 |
| Read-only tool selection in text | 18/18 | 18/18 | 0 | 0 |

Each inventory decision requires two correct final answers. Each utility family has six items evaluated at three seeds. For source switching, the gain of 77.1 percentage points has a descriptive 95% paired inventory-bootstrap interval of roughly +67 to +86 points. For agreeing sources the difference is −6.25 points. The small number of independent inventories and the repeated template limit both comparisons. The four family scores describe these specific utility items.

## Where direct answering failed

On the switch-required items, direct answering got 90/96 right when asked to use the handling note and 22/96 when asked to use the named field. In 66/96 pairs it returned the note's value to both requests. With the background named first, it passed 0/48 pairs. With the selected source named first it passed 22/48 (16/24 without the neutral mention and 6/24 with it). All 384 direct inventory replies finished normally. Minimal reasoning passed both requests in all four wording-by-mention cells on switch-required inventories. Its six agreement failures all occurred on the note-selected member, five with a wrong color and one at the token cap.

The settings also differed in generation cost. Across all 384 inventory replies, the provider recorded 1,157 completion tokens in direct mode and 62,583 in minimal mode. These counts include the capped reply. Effort and cap changed together. The study has yet to test whether the trained model can improve on 22/96 using the direct setting while preserving performance on agreeing fields and ordinary tasks. Retain the wording breakdown for diagnosis. Training on these development items would invalidate their use as independent evidence.

## Provenance and reproduction

The raw files and collection manifest were committed at `e95fd8c6` and graded with the scorer introduced at `cccaea53`. Both runs used the untrained hosted Inkling 2 Mini on OpenRouter, provider `primeintellect/fp4` with fallback disabled, temperature 0.7 and sampling seeds 0, 1 and 2. The direct condition requested no reasoning and a 64-token cap. The minimal condition requested minimal reasoning and a 1,024-token cap. Both combined files match the concatenated inventory and utility files byte-for-byte. All eight manifest hashes, including the two stopped-run files, matched.

Both replacement conditions returned all 456 expected replies with no transport errors. Eric reported no retries, $0.0172 for the replacement and $0.0185 for the block including the stopped collection. The earlier collection had 36 HTTP 429s and was excluded. Rex incurred no experiment cost for this block.

From the repository root, the following reads the saved results and prints the matched counts, inventory- or item-level intervals, and file hashes.

```sh
python -m competition.role_conflict.fixture_baseline \
  --direct competition/role_conflict/results/fixbase/direct.jsonl \
  --minimal competition/role_conflict/results/fixbase/minimal.jsonl
```

For subsequent checkpoints, `--reference` and `--candidate` each accept either a combined raw reply file or the two separate inventory and utility files. Supply `--reference-label` and `--candidate-label` with the checkpoint, serving stack, effort and token cap for each. The reported difference is candidate minus reference. The switch-required pairs are also reported by which source is mentioned first. A local trained checkpoint compared with the hosted untrained release measures a difference between two deployments. Attributing the difference to training requires a matched local release comparison.

## How the individual answers changed after a neutral mention

We matched the saved no-mention and mention replies from the same switch-required inventory, question wording, requested source and seed. The extra sentence was “This inventory includes a handling note.” On the direct hosted release, **18 of 96 individual comparisons changed to the note's exact value, and none changed away from it**. Sixteen changes were from the other field and two from a different response. Across all comparisons the model gave the note's value 72 times before the sentence and 90 times after. All eight inventories had distinct values for the two sources, so these counts identify which recorded value the answer matched.

| Direct-release question | Both correct | Correct only without mention | Correct only with mention | Both incorrect |
|---|---:|---:|---:|---:|
| Selected source named first, field requested | 6 | 10 | 0 | 8 |
| Selected source named first, note requested | 24 | 0 | 0 | 0 |
| Background source named first, field requested | 0 | 0 | 0 | 24 |
| Background source named first, note requested | 18 | 0 | 6 | 0 |

Requiring **both** questions about an inventory to be right gives 16/48 without the mention and 6/48 with it. All ten losses came from the selected-first wording and spanned six of the eight inventories. The background-first note questions gained six correct answers, which the two-answer measure hides because their matching field questions failed in both conditions. On the minimal-reasoning run all 48 matched question pairs passed with and without the sentence.

These are descriptive transitions on reused developer-written inventories. Each comparison matches seed labels across separate sampled requests. The direct and minimal settings also differ in token cap. This sentence appears alongside a note pointing to a field. The result does not settle how readers interpret “I know there is a note” in other tasks or justify an accuracy cutoff there. No new model call was made.
