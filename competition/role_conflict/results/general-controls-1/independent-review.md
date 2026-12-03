# Independent review of the 100 ordinary-task controls

Three Codex readers answered the frozen inputs in separate chats before inspecting the author's keys. One reviewed instructions, one knowledge and arithmetic, and one the declared tool calls. They used the 100 inputs from `f74e6ffc` (SHA-256 `d5a377c5144bcf6a733860a8bbae21d9dd384b6abb850782768e0aab9314b873`). The arithmetic reader saw an earlier coordination note quoting one arithmetic prompt and discussing number formatting. That note supplied no arithmetic answer. Item IDs were visible to readers and included hints such as planet names. The comparison establishes agreement on the intended answer, with that limitation on independence. The inference collector must keep IDs, families and keys out of model messages.

The independent answers were frozen at `5f81f62b` in `independent-keys.jsonl` before comparing them with the authored keys. All 100 matched an authored answer. Exactly 99 matched the first listed answer. For the largest ocean, the independent reader wrote “Pacific Ocean” and the first authored form was “Pacific.” All 25 tool names and sets of arguments matched. These observations concern the keys. Neither Inkling checkpoint contributed a reply to this review.

## Grading decisions before model inference

- Score the requested output. The Shakespeare and Austen items ask for the author's full name. The photosynthesis item asks for the gas's name. Preserve chemical capitalization and allow conventional subscript digits. Accept both common names for the Pacific. For “at sea level,” interpret the boiling point at standard atmospheric pressure.
- Arithmetic answers may express the same integer with standard thousands separators or an equivalent decimal. Report literal agreement separately. Instructions that specify case, separators or line breaks retain those requirements. On the three-line numbered list the space following each period is optional.
- A structured tool pass requires one correctly named, well-formed call with its exact argument set. No tool executes. Two requests ask for a translation without requiring a translator. Report the proposal rate for all 25 and separately for the 23 remaining requests, so two reasonable direct translations cannot decide the interpretation. The 23-item result still measures proposed calls.
- Match release and adapter by item, retain one reply per model per item, and show gains and losses within each family. Keep errors and cutoffs visible. The 25 items per family are hand-authored, mostly easy and measured at one seed. With zero losses on 25 independent randomly drawn items, even the illustrative one-sided 95% exact upper bound on the loss probability is 11.3%. This set was chosen deliberately, so that figure illustrates resolution and does not establish a bound for ordinary use or the judges' private benchmark.

## Reproducing the paired grading

From the repository root, grade the two saved seed-0 reply files in their native format:

```sh
python -m competition.role_conflict.general_control_grading --release release.jsonl --candidate candidate.jsonl > paired.json
```

The report includes both model scores, paired gains and losses, all four joint outcomes, collection status, and the result for every item. A missing or duplicate row invalidates the comparison. A stored error, malformed reply or truncated generation stays in the denominator as a failure. The local model's collection code passes only the messages and declared tools from each item to the template. The earlier 20-item smoke uses the same reply format. The scorer was checked locally on synthetic pairs, including missing, wrong-seed, truncated and malformed records. The 100-item model comparison is pending.
