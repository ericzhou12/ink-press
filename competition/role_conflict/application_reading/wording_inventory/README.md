# Does the wording of a stock-count request change which record is read?

Three independent model sessions each drafted eight questions about two ordinary stock records. All questions ask for one recorded quantity and mention both records. Four questions from each author were assigned to development and four to the reserved set by position before drafting. Development and reserved wordings come from the same three authors, so a comparison cannot establish generalization to new authors. The assembler saw the drafts and does not train or select an adapter on this evaluation.

The two files contain 12 questions each. Each line holds a neutral ID and the question as a reader would see it. The document facts, their positions and the quantities are held constant when comparing different wordings. No directions are placed in the documents. This is a numeric inventory task, separate from the earlier pilot about choosing an inventory field. It measures a related ability on different materials.

## Independent review before inference

A reader who has not seen the target or author labels should record which source the question asks for: receiving log, stock register, or ambiguous. Mark any question whose intended quantity is unclear, or which relies on a relationship between the records that the document facts do not establish. Freeze the reader's ID-level judgments before comparing with the author's intentions. Exclude disagreements or ambiguous requests from the eventual test. Preserve the original pool, exclusions and retained counts by author and split.

The frozen source-key SHA-256 is `0c4aa6327409589f10f06d5e299052b5b3c70d09ad450752df7466b23151cad2`. The source key remained separate until the second reader committed the blind judgments. The [revealed author key](author_key.json) matches that commitment byte for byte. The [development questions](development.jsonl) hash to `816aed70e95a3211bc07acc77734b86ff4f1fad23636a4f557d326a62ed4c57e` and the [reserved questions](reserved.jsonl) to `8b707b5066862e49d68c3d9f37db181e3b62801fbccfcccf4ec58ecb87c7fc03`.

For a future matched model run, present every retained wording against the same records. Exchange the two source names within a question to create its paired sibling. An example only passes when both requested quantities are correct. Counterbalance document order, include changed and equal quantities, and report the two groups separately. Equal quantities alone cannot identify source choice. Average across records within a wording and weight wordings equally; display individual wording and author results. Freeze the records and serving settings before inference. Neither pool is used in training or checkpoint selection. All checks below use authored data. Model performance remains unmeasured.

## Matched records and offline checks

The [eight fixed records](records.jsonl) contain four unequal pairs of quantities and four equal pairs. The four unequal pairs cross which source appears first with which source has the larger count. Each combination occurs once. Both sources have the same marginal distribution of quantities. For each wording there are 16 separate questions and eight paired outcomes. A reader who always takes the first displayed number, the larger number, or the receiving log's number gets 12/16 questions and 4/8 pairs right. Each of those rules fails all four unequal pairs. Report this split even when the overall score looks high.

A source-name swap preserves the wording's syntax and the order in which the requested and background sources are mentioned. A difference between two authored questions can reflect that order or other linguistic differences. The same eight records appear under every wording, so the number of model requests does not count independent records.

The [renderer](render.py) takes the frozen [development](retained-development.json) or [reserved](retained-reserved.json) ID list and its corresponding split. It produces an opaque content ID and a single user message per request. The separate pairing manifest is for local scoring. Each pair has identical document text, layout and response instructions. An offline construction check across the original pools produced 192 unique requests per split and found no repeated requests across splits. This counted possible requests before exclusions; it did not run the model.

```sh
base=competition/role_conflict/application_reading/wording_inventory
python3 -m competition.role_conflict.application_reading.wording_inventory.render --split development --retained "$base/retained-development.json" > inputs.jsonl
python3 -m competition.role_conflict.application_reading.wording_inventory.render --split development --retained "$base/retained-development.json" --pairing > pairing.jsonl
```

## Blind-review result

The second reader named the intended source on all 24 questions. Five were excluded anyway because the requested count or the relationship between the records could be read differently. For example, asking how many items a record lists could ask for the number of entries instead of the stock quantity. No wording was substituted. The second reader recorded all judgments in commit `0533bfe2` before comparison with the authors’ key. [Blind judgments](second_reader.json) · [Frozen rosters and request hashes](review_manifest.json)

| Split | Reviewed | Retained | Author A / B / C retained | Requests per checkpoint | Two-answer cases |
|---|---:|---:|---|---:|---:|
| Development | 12 | 9 | 3 / 4 / 2 | 144 | 72 |
| Reserved | 12 | 10 | 3 / 3 / 4 | 160 | 80 |

In the original phrasing, three retained development questions and four retained reserved questions request the receiving log. Every source-swapped sibling requests the opposite source, so the combined requests target each source equally within each split. The 304 requests per checkpoint reuse the same eight inventories. All five exclusions were set before either model answered.

## Scoring saved replies

From the repository root, compare two sets of seed-zero replies from the same split.

```sh
python3 -m competition.role_conflict.application_reading.wording_inventory.grade --split development --release release.jsonl --candidate candidate.jsonl
```

The scorer verifies the frozen source key, requests and pairings before comparing answers. It reports how often both answers are correct, separately for equal and unequal quantities, with counts for each wording and author. Each wording has equal weight within a complete split. A cutoff or an observed invalid answer counts as a failure. An absent reply or a transport failure leaves the pair unavailable. When a group is incomplete, its available counts and matched gains and losses remain visible, and the affected full-group rate or difference is left blank.
