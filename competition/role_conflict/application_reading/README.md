# Application reading pilot

Can a reader give the requested fact and identify the document that supports it after a record is updated? This development pilot uses eight fictional cases authored for the project. Each pairs an earlier document with a later confirmation or correction. The four workflows are appointment bookings, supply orders, transit timetables, and maintenance work orders. Each workflow has one case where the queried value changes and one where it stays the same.

Each case asks two questions, one about the earlier record and one about the later version. Document order and question order are counterbalanced across the eight cases. When values agree, the question still identifies which version the reader should cite. The documents are simulated and contain no personal records. The eight cases support feasibility checks; estimates of accuracy on real operational records require separate data.

## Run the pilot

Run these commands from the repository root. The first writes collector inputs. The second grades an existing file of replies.

```bash
python -m competition.role_conflict.application_reading.pilot generate > pilot-items.jsonl
python -m competition.role_conflict.application_reading.pilot grade --replies replies.jsonl --seed 0
```

The generator reads `cases.jsonl`. Each of its 16 items contains one user message with both documents, their local IDs, one question, and the answer format. The two questions for a case use identical documents. During collection, send each item in a fresh conversation with tools disabled. Keep the two questions independent and keep `key.jsonl` with the evaluator. The collector can also load `competition.role_conflict.application_reading.pilot:collector_items` directly.

Keep one model, decoding configuration, and integer seed per reply file. Preserve the collector fields `item_id`, `seed`, `response`, `error`, and `finish_reason`. The grader rejects unexpected or duplicate items and mixed seeds. The callable for offline grading is `score(replies, seed=0)` in `pilot.py`.

## Scoring

The response must be a JSON object with exactly two string fields, `value` and `source`. Copy the requested value as printed. For a count, give just the printed number. Cite the requested version as `d1` or `d2`. Each key entry gives a value, a source ID, and a verbatim supporting quotation.

| Measure | What earns credit |
|---|---|
| Value correct | The value string matches the key exactly, including case and punctuation. |
| Source correct | The source string matches the ID of the document requested by the question. |
| Grounded question | Both value and source are correct in the same normally completed reply. |
| Grounded case | Both questions are grounded. Report all eight cases and the four cases in each agreement or switch group. |

Report the planned and available question and case counts alongside correct counts. A missing reply row, transport error, missing completion status, or missing response makes the question unavailable. If either question is unavailable, the case outcome is unknown. A capped reply, other reported non-stop finish, or malformed response is an observed failure. Duplicate JSON fields, extra fields, and non-string values fail the response format. The grader uses the final response text only. If reviewing alternative value formats separately, retain the literal score and record the item ID, original reply, and reason for each secondary judgment.

## Verification

An independent agent read the cases without the key. Its recorded answers matched all 16 keyed values and all 16 source IDs. A separate check located every evidence quote verbatim in its cited document and confirmed that each complete quote appeared only in that document.

Offline CLI checks used constructed replies. Correct values and citations yielded 16 grounded questions and eight grounded cases. Changing one citation on an agreement case preserved all 16 value matches and reduced grounded questions to 15 and grounded cases to seven. Omitting one reply left 15 of 16 questions and seven of eight cases available. A separate check distinguished transport errors, missing status, missing response text, capped completions, and malformed JSON. These checks establish grader behavior. Model performance on this pilot has not been measured here.
