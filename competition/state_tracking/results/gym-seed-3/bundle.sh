#!/bin/bash
# Build a blind, offline bundle from a committed revision in a new directory.
set -euo pipefail
umask 077
dest=${1:?new local directory}
rev=$(git rev-parse --verify "${2:?source revision}^{commit}")
st=competition/state_tracking
r=$st/results
d=$r/gym-seed-3
mkdir "$dest"
mkdir "$dest/code"
printf '%s\n' "$rev" > "$dest/source.revision"
for f in mit.sh prepare.sh; do
    git show "$rev:$d/$f" > "$dest/$f"
done
for f in verify_assets.py expected-assets.json; do
    git show "$rev:$r/reward-transfer-1/$f" > "$dest/$f"
done
git archive "$rev" -- competition/role_conflict/{__init__,endpoint,grade,local_model,replies,score}.py \
    "$st"/{__init__,gym_transfer_worker,reward_transfer_worker,gym_seed_worker}.py \
    "$r"/gym-transfer-1/inputs.jsonl | tar -xf - -C "$dest/code"
git show "$rev:$r/seed-stability-1/replication.sha256" |
    sed -n '/  adapter\//p' | sed 's/^c932956ada56b8846b71e7f40f3faa07af621944fc5a84d9c30497d17e21100e /5c2fd8d50aeda0baf14471571d81a77f3efd71d890013043598bf5e1ddf97308 /' > "$dest/bundle.sha256"
(
    cd "$dest"
    test "$(wc -l < bundle.sha256)" -eq 6
    grep -q '^5c2fd8d5.*  adapter/adapter_model.safetensors$' bundle.sha256
    test "$(find code -type f | wc -l)" -eq 11
    LC_ALL=C find code -type f | LC_ALL=C sort | while read -r f; do shasum -a 256 "$f"; done >> bundle.sha256
    shasum -a 256 expected-assets.json verify_assets.py mit.sh prepare.sh source.revision >> bundle.sha256
    shasum -a 256 bundle.sha256
)
