# Reading the original and revised versions of a record

MIT-APPLICATION-READ-1 establishes how the public, untrained Inkling 2 Mini handles dated records at direct-answer effort. Given the same two documents in separate conversations, can the model give the requested value and cite the right edition for both questions? A model that always uses the newest document can appear accurate whenever a revision leaves the value unchanged. Asking for the document ID on those cases makes this error observable.

## Fixed before inference

Use [the eight fictional cases](../../application_reading/README.md) and [the two public payroll cases](../../application_reading/public_payroll/README.md) already committed in the private checkout. The fictional cases span four workflows, each with a changed and an unchanged field. The public cases paraphrase archived releases and share one document. They are illustrative and scored separately. Neither set is used for training, adapter choice or the sealed evaluation.

Each question runs in a fresh, tool-free conversation. The runtime receives only its user message. Use the public fixed-loop Inkling 2 Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` without an adapter. Use the Halo Hopper 1.3.0 image on one H200, the existing direct-answer text opener, temperature zero, seed tag zero, and at most 96 newly generated tokens per question. No repeat after a failure. Store response text, finish status and token counts before opening the answer keys for grading.

The frozen question file contains the 16 fictional questions followed by the four payroll questions. The SHA-256 hashes of the two generator outputs are `bdd9698a742066f4388c9f96f6a2b2a3d6114d732f9dd61101019cb3f7f7ed87` and `58304ecb2b615225a578a94009b4ffe3ff9cd645f53dbf2067e8c51bb2585d0d`. Concatenated input SHA-256 is `c9a146404887700cf766cf6955824c39e4066bbc0f2d832c31b003bbbc75d727`. The scoring keys stay off the cluster.

## Readout and interpretation

The primary count is the number of fictional cases where both questions have the exact value and the correct document ID. Report a count out of eight, with four changed and four unchanged cases shown separately. For each corpus also show exact value, exact source ID and both correct per question, format failures, cutoffs, and missing answers. Keep payroll at two cases/four questions and display each result. Reuse the original pilot grader. The unit of comparison is a case, and the two payroll cases are correlated. These small descriptive counts do not estimate real user performance.

If correct values have the wrong citation, a value-only evaluation misses a real failure mode. If both dimensions are at ceiling, a later adapter comparison can detect regressions on these cases but gives little room to demonstrate improvement. An adapter effect requires a later run with identical serving and decoding. The variable-loop checkpoint and the ongoing Modal training/readout answer different questions.

## Allocation

Rex's MIT Engaging research allocation is the sole resource requested. Stage the public container and model using one CPU job (four CPUs, up to 32 GiB and 120 minutes). Require successful staging before the single H200 job (four CPUs, 96 GiB and 30 minutes). Stop on an input or asset verification failure, runtime error, preemption, or time limit. Preserve partial replies, report realized resource use using Slurm, and keep any later retry separately identified. No commercial model API participates in this experiment.
