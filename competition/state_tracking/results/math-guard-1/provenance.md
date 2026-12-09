# Sources of the math questions quoted in model replies

The [selection file](selection.jsonl) records IDs and request checksums. Some of the
saved replies repeat the question in the reasoning field. This note identifies the
sources of those passages. The [original design](design.md) gives the file hashes,
sampling rule and grading method. The [two reply files](manifest.json) are unchanged.

## Source checks

- **GSM8K.** The 1,319 question strings in the pinned [Hugging Face test file](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)
  matched [OpenAI's test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)
  in order, including the 20 selected here. The original file's Git blob is
  `e4c2ff4942b9a78bd74f04141224c11e28d12dc9`. See the [upstream notice](LICENSE.gsm8k).
- **MATH-500.** The [dataset card](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/README.md)
  identifies OpenAI's subset of [MATH](https://github.com/hendrycks/math/tree/985bdc1696e88e8643f081a0ff4719da39f2ae2a).
  The pinned 446,564-byte file has the exact SHA-256 in the
  [PRM800K test split's Git LFS pointer](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/math_splits/test.jsonl).
  See the [PRM800K notice](LICENSE.prm800k) and [MATH notice](LICENSE.math).

The notices reproduce the repository licenses at the linked revisions. The MATH-500
card does not specify a license. These source checks do not establish the rights to
every underlying contest problem.

## What the replies repeat

We compared the problem text, without our added instruction, with both text fields
of every archived reply on December 9. All 50 original request hashes matched after
adding the instruction back. Each count below refers to a model reply. A problem may
appear in both models' replies.

| Source and model | Replies | Entire problem verbatim in reasoning | Entire problem after collapsing whitespace |
| --- | ---: | ---: | ---: |
| GSM8K, release | 20 | 2 | 4 |
| GSM8K, GRPO | 20 | 2 | 4 |
| MATH-500, release | 30 | 0 | 0 |
| MATH-500, GRPO | 30 | 0 | 0 |

Across the two models, the four literal matches cover three distinct GSM8K questions.
The eight whitespace-normalized matches include the four literal matches and cover
five distinct questions. Neither model repeated a whole question in the final-answer
field. The longest exact excerpts of MATH-500 questions in the reasoning field
were 86 characters for the release and 69 for GRPO, both on row 27 of the selection.

To repeat the check, match each reply to its selection by `item_id`. Use the zero-based
GSM8K row or the MATH-500 `unique_id` as in [the builder](../../public_math.py).
Test `problem in (field or "")` for each of `reasoning` and `response`. For the last
column apply `" ".join(text.split())` to both strings first. For excerpt lengths,
measure the longest contiguous substring common to the original strings, retaining
case, punctuation and whitespace. This checks literal overlap with each reply's own
question. It does not detect paraphrases or compare against reference solutions.
