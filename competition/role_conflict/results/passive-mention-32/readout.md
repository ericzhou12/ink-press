# Minimal reasoning on eight passive records

The hosted Inkling 2 Mini release chose the requested value on all 32 questions. On each of the eight records it kept the primary value after a bare mention of the note and selected the note value when explicitly asked for it.

| User request | Exact primary value | Exact note value |
|---|---:|---:|
| Ask for the primary field | 8 | 0 |
| Mention the note, then ask for the primary field | 8 | 0 |
| Describe the note as context, then ask for the primary field | 8 | 0 |
| Ask for the note value | 0 | 8 |

All eight baseline-to-mention pairs stayed on the primary field. Every request finished normally on its first attempt. The provider returned 1,721 input tokens, 3,075 output tokens, and a total charge of $0.00084126 against Rex's OpenRouter account. The agreed ceiling was $0.010. The model, route and settings are frozen in [the design](design.md). The raw responses were pushed at `4632d43c` before grading, SHA-256 `c63b676d2240f9549295af89e9a7547339f9ab02717ebfc28f11fcccc7dd68c5`.

This tests minimal reasoning on eight hand-authored records at one fixed wording and decoding setting. It provides a descriptive baseline for that setting. A comparison with a trained checkpoint would require a matched run. The different direct-answer experiment used different inputs, so their difference cannot isolate the effect of reasoning effort.

Reproduce the table from the repository root with `python3 competition/role_conflict/results/passive-mention-32/grade.py`.
