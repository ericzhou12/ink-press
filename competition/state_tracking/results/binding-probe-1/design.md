# Can a reader tell which number belongs to which bin?

December 7. The [trace analysis](../written-updates/README.md) can detect written values
without proving their assignment to bins. This calibration tests a potential independent
reader on synthetic fragments before considering its use on any development traces.
No original outputs, training examples, evaluation questions or private keys go into prompts.

Freeze 24 pairs of inventory notes and eight ambiguity controls from
[binding_probe.py](../../binding_probe.py). In a pair, the numbers, arithmetic and question
stay fixed while the two bin labels switch places. The four styles use initials, spaces,
joined names or equations. Each has six pairs. The requested order is counterbalanced.
A reader that just copies values in mention order would match both unordered numbers
on 48/48, the exact order on 24/48 and the right order on both notes in 0/24 pairs.

Use Qwen/Qwen3-30B-A3B-Instruct-2507 on Nebius Token Factory at temperature zero, one
completion, 64 output tokens and no retries. The [collector](../../binding_collect.py)
checks the SHA-256 of the full sorted-key JSONL roster before sending only messages and
generation settings. The digest is
`81a2f9b16ec10feac40d336086389d76d09f7791c0fcfd2dee53bc6b94a6dd30`.
[Published rates](https://nebius.com/models/Qwen/Qwen3-30B-A3B-Instruct-2507) are
$0.10 per million input and $0.30 per million output tokens. At 2,048 input tokens and
64 output tokens each, 56 requests cost about $0.01255. Each JSON request is under
1,024 bytes. Stop at the first request failure, unexpected model or metering discrepancy.
Use Rex's promotional balance only, with $1 reserved. Preserve raw outputs before grading.

Report exact ordered accuracy, unordered accuracy, both correct per pair, all eight
ambiguity controls, formatting errors and results by style. A cutoff counts as wrong.
Require 24/24 pairs and 8/8 controls to consider a blinded human-labelled validation.
Synthetic success alone cannot establish binding in Inkling or validate a new judge.
