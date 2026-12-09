# Preflight for GYM-SEED-3

The blind bundle was prepared from `270c5e59a8adcb1f624ea9c8e3f9b911735ad96c`.
Its [manifest](mit-bundle.sha256) has SHA-256
`1780f8bda73b4fa43bd4dc6eff370e98506088ff05ca3903b10fcad41b8c79cd`.
This records local preparation only. The existence and digests of the original remote
checkpoint must still be checked before allocating hardware.

Rebuild in a fresh directory from the repository root with
`bash competition/state_tracking/results/gym-seed-3/bundle.sh NEW_PATH 270c5e59a8adcb1f624ea9c8e3f9b911735ad96c`.
Compare the manifest byte for byte. No training data, solution roster or model weights are
in the local bundle. The only JSONL is the blind request file.

On MIT, [prepare.sh](prepare.sh) copies two files from the seed 3 checkpoint and the
four identical processor assets from the replication directory. It verifies all six
against the manifest before submission. The [worker](mit.sh) independently checks the
manifest and the cached container and model. A new output directory is mandatory.

The maximum run time includes startup and saving. Do not submit after 13:30 Eastern
on December 9. No fallback is registered. Preserve any preemption or incomplete output
without grading. For a completed collection check the retrieved output with

```sh
python -BS -m competition.state_tracking.gym_seed_worker --audit RAW_DIRECTORY \
  --revision 270c5e59a8adcb1f624ea9c8e3f9b911735ad96c
```

The audit checks the prompt length digest, reply order, metadata and hashes. The local
backend reports a null attempt count. The command sets one attempt, and the audit rejects
any explicit retry count. Retain originals privately and share only hashed, ungraded
final-response fields with the independent grader as specified in the [design](design.md).
