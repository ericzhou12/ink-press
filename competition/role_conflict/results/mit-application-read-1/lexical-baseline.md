# Can word overlap identify the requested source?

A reader can sometimes choose a payroll release from words repeated in the question. We measured how often one simple retrieval rule succeeds before collecting any Inkling answers.

For each question in the two frozen case files, take its original text and the two document texts. Lowercase each string, extract its unique words with the regular expression `[a-z0-9]+`, and count how many question words appear in each document. Select the document with the larger count. An equal count is an abstention. The rule uses all words, including common words, and omits the shared answer-format instructions. It makes no value prediction. The predictions were fixed before looking up their source IDs in the two pilot answer keys.

| Cases | Correct citations | Incorrect | Abstentions | Both citations correct |
|---|---:|---:|---:|---:|
| Fictional, value changed | 4/8 | 2 | 2 | 0/4 |
| Fictional, value unchanged | 6/8 | 2 | 0 | 2/4 |
| Public payroll | 4/4 | 0 | 0 | 2/2 |

All 20 questions were present. The two ties were `sim-06/q2` and `sim-08/q1`. The four incorrect predictions were `sim-01/q1`, `sim-03/q2`, `sim-04/q2`, and `sim-05/q2`. Each pair denominator includes cases with an abstention.

Matching both payroll citations is possible on these examples using only word overlap. The model's value and citation must therefore be examined together, including the values for January and February in the shared March release. The eight fictional cases offer a harder citation check for this particular rule. This comparison describes the fixtures and does not identify how a model arrives at an answer.
