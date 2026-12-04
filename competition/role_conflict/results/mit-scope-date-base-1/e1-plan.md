# Matched E1 comparison on MIT

The release answered 15 of 16 questions correctly, including seven of eight paired cases. The planned comparison asks whether the registered E1 adapter fixes the missed start date and preserves the cases the release passed. Use the same site-and-date questions, model revision, Halo image, H200 GPU class, seed zero, greedy direct-answer decoding and 96-token cap. Each question is isolated. Report question and pair gains and losses, with the value and evidence citation both required. With eight cases and one possible pair gain, this is an exploratory comparison on this roster.

The team-only asset came from the private GitHub release `team-e1-adapter`. Its archive SHA-256 is `cc83424f64d7d10a98ae97782edeaf64fbbd6b8127c5e6c5fc0d06591ab4d130`. The bundle accepts exactly six pinned inference files. The optimizer scheduler and other training metadata are kept outside the run. The worker receives the candidate as read-only files and keeps credentials and answer keys outside the container. [Package builder](prepare.py)

From the repository root, the following command builds the local package from the verified inference files. It makes no cluster request.

```sh
base=competition/role_conflict/results/mit-scope-date-base-1
python3 "$base/prepare.py" e1-inference.tar --e1 "$verified_adapter_files"
```

The release and adapter share identical templates, tokenizer vocabularies and processor configurations. Their tokenizer configuration files differ, so the collector compares the actual prompt token IDs, direct-answer opening and stop and pad IDs inside the pinned image before model loading. A mismatch aborts the run. Successful collection records the number of matched prompts and a digest of their token IDs. This check covers the two conditions on MIT. The sampled Modal collections use different inputs and decoding settings and remain a separate result.

The pending allocation is Rex's MIT `mit_general` on `mit_preemptable`, using one H200, four CPUs and 96 GB of host memory. The estimate is three GPU minutes and the cap is ten. Stop at 16 replies, the first infrastructure failure or the time cap. The comparison awaits confirmation of the allocation. No candidate responses have been collected.
