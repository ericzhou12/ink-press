# Reading original and revised payroll estimates

An analyst reconstructing a historical report needs the estimate available on its publication date. This companion to the simulated reading pilot asks for the original estimate and the first revision of the U.S. monthly change in seasonally adjusted total nonfarm payroll employment. It covers January and February 2024. Each answer requires a count of jobs and the ID of the release supporting that count.

## Source provenance

The documents in `cases.jsonl` are project-authored paraphrases of three archived U.S. Bureau of Labor Statistics *Employment Situation* releases. The evidence excerpts in the separate `key.jsonl` reproduce text from those paraphrases. Each row below names the local document containing the corresponding release.

| Release date | Documents in the pilot | Estimate used |
|---|---|---|
| February 2, 2024 | January case, d1 | Original January estimate. [BLS release](https://www.bls.gov/news.release/archives/empsit_02022024.htm) |
| March 8, 2024 | January and February cases, d2 | First January revision and original February estimate. [BLS release](https://www.bls.gov/news.release/archives/empsit_03082024.htm) |
| April 5, 2024 | February case, d1 | First February revision. [BLS release](https://www.bls.gov/news.release/archives/empsit_04052024.htm) |

January presents the earlier release and asks the original-estimate question first. February reverses both orders. The March document is identical in both cases. These two correlated cases illustrate historical document reading. Public figures or dates may be familiar from training. The pilot provides no external-user validation or measured model score.

## Run and score

From the repository root, generate the four independent prompts and then grade a saved run.

```sh
python -m competition.role_conflict.application_reading.pilot generate --pilot public-payroll > payroll-items.jsonl
python -m competition.role_conflict.application_reading.pilot grade --pilot public-payroll --replies payroll-replies.jsonl --seed 0
```

For collection, pass only each generated `messages` list in a fresh conversation. Keep item IDs with the collector and answer keys with the evaluator. The generator reads only the case file. Each response must give the count exactly as printed, including the comma, and its document ID. File format and grading follow the [companion pilot](../README.md). Report value accuracy and citation accuracy out of four, plus the number of monthly cases with both answers and citations correct out of two.

An offline check of the CLI with constructed replies produced four grounded answers and two complete cases. Changing one citation kept all four values correct and reduced the grounded scores to three answers and one complete case.

Two additional checks used the four values independently transcribed from the archives. Always returning the original release earned two of four values and zero of two complete months. Swapping January and February within the shared March release kept all four citations correct, but only two values and zero complete months were correct. This checks whether the grader catches an error that a source-ID-only score would miss.
