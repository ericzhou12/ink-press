# Variable-loop checkpoint size and loader evidence

On December 3, 2026, the public Hub API listed the ungated research checkpoint at revision `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`. We fetched file metadata, small JSON files and public source code. No weight file was fetched. [Pinned Hub file listing](https://huggingface.co/api/models/thinkingmachines/TML-d24-varloop-research/tree/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c?recursive=true&expand=false&limit=1000)

| Download scope | Bytes | GiB |
|---|---:|---:|
| One shard named in the model index | 19,526,019,168 | 18.185 |
| Shard and all config, index, processor, template and tokenizer files | 19,555,785,332 | 18.213 |
| Separate `mtp.safetensors` file | 635,801,416 | 0.592 |
| All 15 repository files, including MTP, documentation and evaluation metadata | 20,191,630,130 | 18.805 |

There is one indexed shard, `model-00001-of-00001.safetensors`. The index lists 19,525,870,752 bytes of tensor payload; the Hub lists 148,416 additional bytes for the file including its header. The MTP sidecar is outside that index. All support files in the second row add 29,766,164 bytes. An unrestricted snapshot would fetch the fourth row. These sizes omit cache filesystem overhead and temporary files. [Pinned model index](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c/model.safetensors.index.json)

The configs identify `Inkling2LoopForConditionalGeneration`, family `inkling2_loop`, with a ModelOpt NVFP4 quantization declaration. The companion and the registered release have the same 1,244 indexed tensor names and identical parsed `hf_quant_config.json` objects. This supports using the same **native loader**. It does not establish identical trained weights. The companion is a different model. Halo reports roughly 49 GiB of resident weights for its BF16 **standard release** run. A BF16 research pilot must budget for weights, activations, cache and workspace on top of the separate snapshot disk requirement. Its actual peak remains unmeasured. [Research config](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c/config.json) · [Release config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json) · [Halo's model and memory notes](https://github.com/whitecircle/halo/blob/2ffbfc15639dc288163214618e17a2e76d63c1fa/agent-docs/models/inkling2.md#inkling-2-mini)

## What the official image supports

The competition's Hopper training image is `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Its release documentation specifies Transformers 5.24.1 and PyTorch 2.11.0+cu130. Native looped Inkling support appeared in Transformers 5.24.0. Git tag v5.24.1 resolves to commit `e68083bdf4035ba6d75976a3b7ce15c98a61f278`. The native text config converts the serialized `loop_config.num_passes` into `loop_num_passes` during initialization. The snapshot lists no Python implementation file. [Image stack](https://github.com/whitecircle/halo/blob/2ffbfc15639dc288163214618e17a2e76d63c1fa/agent-docs/infrastructure/docker.md#image-matrix) · [Dockerfile](https://github.com/whitecircle/halo/blob/2ffbfc15639dc288163214618e17a2e76d63c1fa/Dockerfile) · [Native config source](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/inkling2_loop/configuration_inkling2_loop.py#L144-L177)

We applied the same CPU routing projection documented in [the preflight](config-preflight.md) to the **v5.24.1 source**. The tagged file SHA-256 was `1c8e65b45a11c13ecad86c088105acd5e4567123ef6599844a95912d242e9f28`. Although the full files differ, the extracted routing syntax trees matched, and the two programs produced the same physical-layer and offset-index sequences at each of 1–5 passes. There were 24, 36, 48, 60 and 72 visits. This confirms the public version's static control flow on markers. It leaves the installed image, numerical kernels, memory and speed to a live test. [Tagged decoder](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1350-L1442)

The team stack at `c5cda7e5` resolves the native config with `trust_remote_code=False`, applies Halo family patches, constructs and finalizes the BF16 model on CUDA, and warms its attention kernels. Its existing Modal suite points to the standard-release snapshot. For the companion, the plausible path is a separately pinned research snapshot with its own processor, adapter unset, and an explicit pass count applied to the resolved text config **before** model construction. Recover the resolved count from the actual model and count layer calls and distinct cache positions at least once per condition. Preserve fresh request caches. This provenance review did not exercise the paid image or fetch the checkpoint. [Team local model loader](../../local_model.py) · [Team Modal entry points](../../modal_app.py) · [Halo native config and model build](https://github.com/whitecircle/halo/blob/2ffbfc15639dc288163214618e17a2e76d63c1fa/halo/model_loading/model_preparation.py#L121-L171)

## Reproduce the byte counts

Run with standard Python and public network access. It reads the pinned tree and weight index only. File sizes use 1 GiB = 1,073,741,824 bytes.

```python
import json
from urllib.request import urlopen

repo = "thinkingmachines/TML-d24-varloop-research"
revision = "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
tree = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true&expand=false&limit=1000"
with urlopen(tree, timeout=30) as response:
    assert not response.headers.get("Link"), "Follow pagination before summing"
    sizes = {row["path"]: row["size"] for row in json.load(response) if row["type"] == "file"}
with urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors.index.json", timeout=30) as response:
    index = json.load(response)
shards = set(index["weight_map"].values())
excluded = {"mtp.safetensors", ".gitattributes", "README.md", ".eval_results/TML-d24-varloop-research.yaml"}
print(len(sizes), sum(sizes[name] for name in shards), index["metadata"]["total_size"])
print(sum(size for name, size in sizes.items() if name not in excluded), sizes["mtp.safetensors"], sum(sizes.values()))
```
