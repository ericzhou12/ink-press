# DETAIL-1 collection record

MIT Engaging accepted job 32286623 on December 8 at 17:30:52 Eastern. The scheduler
reported one H200 in `mit_preemptable`, a 4 h 20 min limit, no requeue and a
December 9 08:00 Eastern deadline. The job was pending at submission. The earlier
scheduler estimate was a dry run. No second collection was submitted.

Before submitting, the collector checked all 20 entries of the [manifest](mit-bundle.sha256)
locally and on the remote host. Both copies of the manifest had SHA-256
`c8ce630ec7dd9bb7bdf6943c1f681094da338344c87bbadd38dddc453d0dc027`.
The [pinned worker](source.revision) and [MIT amendment](mit-amendment.md) govern collection.

## Tokenizer check

The adapter and release have byte-identical tokenizer JSON, processor configuration
and chat template. Their tokenizer configuration files differ. The release lists
60 added tokens separately and the adapter stores the same records in the shared
tokenizer JSON. The 15 named special tokens agree.

As a local check, load each set of four files with Transformers 5.24.1
`AutoTokenizer.from_pretrained` and Tokenizers 0.23.1. For each registered request
in file order, call `apply_chat_template` with `tokenize=False` and
`add_generation_prompt=True`, omitting reasoning effort. Encode each rendered
string with `add_special_tokens=True`. The two vocabularies agree on all 200,058
entries. All 44 rendered requests and token ID sequences matched at the default
effort of 0.9. Each side has 7,232 prompt tokens, ranging from 48 to 367 per request.
The list of ID lists serialized with Python's `json.dumps(ids, separators=(",", ":"))`
and encoded in UTF-8 has SHA-256
`190ae691f69cb22f82c073e75dfa1ca95dd25f0b5d734c13049518543824d125`.

At minimal effort the same method reproduced all 360 recorded prompt lengths in
[PAIRED-DEV-1](../paired-dev-1/README.md). This local check measures input formatting.
The actual MIT run still requires matching prompt lengths and a complete receipt
before independent grading.

## Closed without a verdict

MIT [accounting](incomplete/accounting.tsv) records preemption at 18:21:57 Eastern,
44 minutes 30 seconds after the job started. The release wrote the first 22 of 44
requested replies. The adapter never started. There are zero matched pairs.
The scheduler state takes precedence over the zero exit code.

[Retrieval checksums](incomplete/retrieval.sha256) match the three surviving files
on the host. They were recorded after interruption, separate from the missing
worker completion receipt. The input digest, commands, checkpoint digests and
ordered response IDs matched the frozen collection plan. The complete-run audit
rejected this partial record as expected. Under the [amendment](mit-amendment.md)
there is no grading, retry or backfill. Whether shorter replies omit requested
details remains an open question.
