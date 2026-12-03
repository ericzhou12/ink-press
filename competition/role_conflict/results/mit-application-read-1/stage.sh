#!/bin/bash
#SBATCH --job-name=halo-app-stage
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

run=$(realpath -e "${1:?supply the absolute scratch run directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch"/* && -O "$run" && ! -e "$run/assets" ]]
cd "$run"
mkdir stage.work
work=$run/stage.work
mkdir -p "$work"/{assets/model,home,tmp,cache}
printf '{"auths":{}}\n' > "$work/auth.json"
export TMPDIR="$work/tmp" APPTAINER_TMPDIR="$work/tmp" APPTAINER_CACHEDIR="$work/cache"
export APPTAINER_CONFIGDIR="$work/home/.apptainer"
public=(env -i PATH=/usr/bin:/bin HOME="$work/home" TMPDIR="$TMPDIR"
        APPTAINER_TMPDIR="$APPTAINER_TMPDIR" APPTAINER_CACHEDIR="$APPTAINER_CACHEDIR"
        APPTAINER_CONFIGDIR="$APPTAINER_CONFIGDIR" LANG=C)

expected=aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
image="docker://public.ecr.aws/whitecircle/halo@sha256:$expected"
apptainer=/orcd/software/core/001/pkg/apptainer/1.4.2/bin/apptainer
"${public[@]}" "$apptainer" version
"${public[@]}" python3 - "$expected" "$work/assets/oci-manifest.json" <<'PY'
import hashlib
import json
import pathlib
import sys
import urllib.request

digest, output = sys.argv[1:]
registry = "https://public.ecr.aws"
with urllib.request.urlopen(registry + "/token/?service=public.ecr.aws&scope=repository:whitecircle/halo:pull",
                            timeout=30) as response:
    token = json.load(response)["token"]
request = urllib.request.Request(
    registry + "/v2/whitecircle/halo/manifests/sha256:" + digest,
    headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.docker.distribution.manifest.v2+json"},
)
with urllib.request.urlopen(request, timeout=30) as response:
    manifest = response.read(1_000_001)
if hashlib.sha256(manifest).hexdigest() != digest:
    raise ValueError("Public image manifest digest mismatch")
pathlib.Path(output).write_bytes(manifest)
PY
printf '%s  %s\n' "$expected" "$work/assets/oci-manifest.json" | sha256sum -c -
echo "Building the pinned public Halo SIF on CPU"
"${public[@]}" "$apptainer" build --authfile "$work/auth.json" --disable-cache \
    --mksquashfs-args "-processors 4 -mem 4G" "$work/assets/halo.sif" "$image"
(cd "$work/assets" && sha256sum halo.sif > halo.sif.sha256)

# Only data, configuration, and tokenizer files from the public base release are fetched.
# Each object is checked against its pinned LFS SHA-256 or its size-prefixed Git blob hash.
echo "Fetching and verifying the pinned public model"
"${public[@]}" python3 - "$work/assets" <<'PY'
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys

assets = pathlib.Path(sys.argv[1])
revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
files = """
chat_template.jinja 6868 cae99e08917fe3d9ff21551a7c9a835981c69032
config.json 2722 e6c170c3fb666c50e3b509493b6b7a8f948b7d15
generation_config.json 98 1b5d49d129001d2be58c2f254bfae3221eab6d96
hf_quant_config.json 67924 ec915fa4d2b07bfe26240f71e981d34778022baf
model-00001-of-00001.safetensors 19526019168 65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1
model.safetensors.index.json 109300 3b835a38066039133931b604a0734dfae89a644e
mtp.safetensors 635801416 7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
processor_config.json 461 0e6df76a75a15f8af795dc08346dad6741f6421e
special_tokens_map.json 529 e4fe9735b528be1c630eb832d655fc8c4c2c309f
tiktoken/tokenizer.model 3386494 f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8
tokenizer.json 26178678 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
tokenizer_config.json 13235 abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa
"""
manifest = {}
for row in files.strip().splitlines():
    name, length, digest = row.split()
    path = assets / "model" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{}/{}".format(revision, name)
    subprocess.run(["curl", "-q", "--fail", "--silent", "--show-error", "--location",
                    "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "8",
                    "--connect-timeout", "15", "--retry", "2", "--output", str(path), url], check=True)
    if path.stat().st_size != int(length):
        raise ValueError("Size mismatch for " + name)
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(("blob " + length + "\0").encode()) if len(digest) == 40 else None
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
            if git_blob is not None:
                git_blob.update(chunk)
    if (git_blob or sha256).hexdigest() != digest:
        raise ValueError("Digest mismatch for " + name)
    manifest[name] = {"bytes": int(length), "sha256": sha256.hexdigest(), "hub_digest": digest}
    print("Verified " + name, flush=True)
(assets / "model-manifest.json").write_text(json.dumps(
    {"release": "thinkingmachines/Inkling-2-Mini", "revision": revision, "files": manifest,
     "verified_utc": datetime.datetime.utcnow().isoformat() + "Z"}, indent=2) + "\n")
PY

# One atomic directory rename publishes the verified inputs to the dependent GPU job.
mv -T "$work/assets" "$run/assets"
echo "Public model and image ready. Verification records are in assets/."
