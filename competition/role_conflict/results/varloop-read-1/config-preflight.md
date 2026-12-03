# CPU routing preflight for the variable-loop checkpoint

On December 3, 2026, we tested which numbered decoder layers and cache positions the upstream Transformers schedule visits at each proposed depth. This preflight used three small downloads, consisting of the two pinned public JSON configs and a pinned implementation source file. It required no model weights, tokens, GPU time or sponsor credits.

| Checkpoint | Passes | Decoder visits | Visits on passes after the first through the middle block | Distinct cache indices |
|---|---:|---:|---:|---:|
| Inkling 2 Mini | 3 | 48 | 24 | 48 |
| Variable-loop research checkpoint | 1 | 24 | 0 | 24 |
| Variable-loop research checkpoint | 2 | 36 | 12 | 36 |
| Variable-loop research checkpoint | 3 | 48 | 24 | 48 |
| Variable-loop research checkpoint | 4 | 60 | 36 | 60 |
| Variable-loop research checkpoint | 5 | 72 | 48 | 72 |

Both published configs contain 24 physical layers and set the default to three passes over layers 6–17 inclusive. The release's variable-loop flag is false and the research checkpoint's is true. Thinking Machines reports training the latter at 1–5 passes during midtraining, with reinforcement learning at three. [Pinned release config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json) · [Pinned research config](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c/config.json) · [Thinking Machines report](https://thinkingmachines.ai/news/inkling-2-mini/)

## Method

The script verifies the SHA-256 of each input. It extracts the decoder traversal from the syntax tree of the pinned Transformers forward method. It retains the original Python loop iterators, layer slices and cache-offset arithmetic and replaces decoder calls with a recorder. It runs that control flow on a list of numbered layer markers using normalized config fields. For each call the recorder stores the physical layer index and its offset cache index. The script verifies the entire visit order, including the tail returning to layers 18–23, and verifies that each scheduled cache index occurs once. The cache indices represent addresses in the schedule. No key/value tensors were allocated. [Upstream traversal](https://github.com/huggingface/transformers/blob/4d486205a390655c6e9706e7ad2ecb70c6433a6e/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1394-L1484) · [Upstream configuration normalization](https://github.com/huggingface/transformers/blob/4d486205a390655c6e9706e7ad2ecb70c6433a6e/src/transformers/models/inkling2_loop/configuration_inkling2_loop.py#L139-L171)

Reproduce from the repository root with Python 3 and network access to the two public hosts.

```sh
python3 competition/role_conflict/results/varloop-read-1/config_preflight.py
```

This tests the upstream schedule with the requested count supplied to the normalized config. The experiment runner must still log the **loaded** config, actual layer visits and cache behavior on its own software stack before scoring. Accuracy, generated-token counts, memory and latency remain open. The 24-versus-48 visit counts at one and three passes do not imply a twofold speedup.
