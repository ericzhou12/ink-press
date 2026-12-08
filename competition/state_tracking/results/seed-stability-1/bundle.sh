#!/bin/bash
# From repo root, build both bundles from a committed revision in a new local directory.
set -euo pipefail
umask 077
dest=${1:?fresh directory}
rev=$(git rev-parse --verify "${2:?source revision}^{commit}")
st=competition/state_tracking
r=$st/results
d=$r/seed-stability-1
mkdir "$dest"
for mode in reference replication; do
    t=$dest/$mode
    mkdir "$t"
    printf '%s\n' "$rev" > "$t/source.revision"
    printf '%s\n' "$mode" > "$t/mode"
    for f in run.sh inner.sh inputs.jsonl; do
        git show "$rev:$d/$f" > "$t/$f"
    done
    for f in verify_assets.py expected-assets.json; do
        git show "$rev:$r/mit-rehearse-1/$f" > "$t/$f"
    done
    paths=(halo pyproject.toml competition/role_conflict/{__init__,endpoint,grade,local_model,replies,score}.py)
    if [[ "$mode" == replication ]]; then
        paths+=(scripts/training/grpo/offline.py competition/role_conflict/preflight.py
                "$st"/{__init__,pool,generator,machine,budgets,readout,evaluate,prompt_baseline}.py
                "$st"/{train.sh,inkling2-mini-offline-grpo-lora.yaml}
                "$r"/pool-st-1/{train_items,replies}.jsonl)
        git show "$rev:$r/reward-transfer-1/mit-bundle.sha256" |
            sed -n 's|  adapters/ordinary/|  adapter/|p' > "$t/bundle.sha256"
    else
        git show "$rev:$r/detail-1/mit-bundle.sha256" |
            sed -n '/  adapter\//p' > "$t/bundle.sha256"
    fi
    test "$(wc -l < "$t/bundle.sha256")" -eq 6
    git archive --format=tar "$rev" -- "${paths[@]}" | gzip -n > "$t/source.tar.gz"
    (
        cd "$t"
        shasum -a 256 expected-assets.json source.tar.gz source.revision mode inputs.jsonl verify_assets.py run.sh inner.sh >> bundle.sha256
        printf '%s ' "$mode"
        shasum -a 256 bundle.sha256
    )
done
