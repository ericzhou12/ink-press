#!/bin/bash
set -euo pipefail
umask 077
out=/research/output
python - <<'PY'
import torch,transformers,halo
print(torch.__version__,transformers.__version__,flush=True)
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'H200' in p.name and p.total_memory>100*2**30
print(p,flush=True)
PY
date +train_start=%s > "$out/timing.txt"
bash competition/state_tracking/train.sh /research/output/run
date +train_end=%s >> "$out/timing.txt"
(
 cd "$out/run/data"
 sha256sum grpo_rows.jsonl grpo_rows.jsonl.validation > "$out/rows.sha256"
 sha256sum -c <<'HASH'
bf18cab3cec101ec25eef99ec37c53a83da62a15511662488da0af9bb49fc7e0  grpo_rows.jsonl
5553a48959df43e98a7ad7546d22d840de676df183285c70798b4a3774cf646d  grpo_rows.jsonl.validation
HASH
)
python - <<'PY'
from pathlib import Path
import json,hashlib
root=Path('/research/output')
d=root/'run/checkpoints/checkpoint-71'
s=json.loads((d/'trainer_state.json').read_text())
assert s['global_step']==71
rec={k:s.get(k) for k in ['global_step','epoch','max_steps']}
for f in ['adapter_model.safetensors','adapter_config.json','trainer_state.json']:
 rec[f]=hashlib.sha256((d/f).read_bytes()).hexdigest()
(root/'checkpoint.json').write_text(json.dumps(rec,sort_keys=True,indent=2)+'\n')
PY
python -u -m competition.role_conflict.replies --local-model /research/model \
  --adapter /research/output/run/checkpoints/checkpoint-71 --items /research/inputs.jsonl \
  --out /research/output/replies.jsonl --seeds 0 --temperature 0.7 --max-tokens 768 \
  --concurrency 1 --retries 1 --extra-body '{"reasoning_effort":"minimal"}'
test "$(wc -l < "$out/replies.jsonl")" -eq 6
date +eval_end=%s >> "$out/timing.txt"
