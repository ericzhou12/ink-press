"""Check pinned Inkling configuration and decoder routing on CPU without model weights."""

import ast
import hashlib
import json
import sys
import urllib.request
from types import SimpleNamespace

HF = "https://huggingface.co/thinkingmachines"
TRANSFORMERS = "https://raw.githubusercontent.com/huggingface/transformers/4d486205a390655c6e9706e7ad2ecb70c6433a6e/src/transformers/models/inkling2_loop"
RELEASE = (
    "Inkling-2-Mini",
    "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
)
RESEARCH = (
    "TML-d24-varloop-research",
    "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c",
    "32a0abdfa3deb7bf6da7f411570cb7828dca4db569205d6ec04e52ce97fd9c9f",
)


def fetch(url, expected_hash):
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("Unexpected source bytes: " + url)
    return data


def route_projection(body):
    """Retain only reviewed arithmetic, actual Python loop iterators, and layer call sites."""
    schedule = []
    for node in body:
        if isinstance(node, ast.For):
            node.body = route_projection(node.body)
            schedule.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
            if target in {"loop_start", "loop_end", "num_loop_layers", "cache_offset"}:
                schedule.append(node)
            if target == "new_hidden_states" and isinstance(node.value, ast.Call):
                if not (isinstance(node.value.func, ast.Name) and node.value.func.id == "decoder_layer"):
                    raise ValueError("Unexpected decoder call")
                offset = next((kw.value for kw in node.value.keywords if kw.arg == "cache_offset"), ast.Constant(0))
                call = ast.Call(ast.Name("visit", ast.Load()), [ast.Name("decoder_layer", ast.Load()), offset], [])
                schedule.append(ast.Expr(call))
    return schedule


def trace_schedule(program, config):
    model_stub = SimpleNamespace(config=config, layers=list(range(config.num_hidden_layers)))
    trace = []

    def visit(layer, offset):
        trace.append((layer, layer + offset))

    exec(program, {"__builtins__": {}, "enumerate": enumerate, "range": range, "self": model_stub, "visit": visit})
    return trace


def main():
    source = fetch(
        f"{TRANSFORMERS}/modeling_inkling2_loop.py", "6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5"
    )
    compiled = ast.parse(source)
    model = next(
        node for node in compiled.body if isinstance(node, ast.ClassDef) and node.name == "Inkling2LoopTextModel"
    )
    forward = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    route = ast.Module(body=route_projection(forward.body), type_ignores=[])
    program = compile(ast.fix_missing_locations(route), "<pinned routing projection>", "exec")
    sys.stdout.write("checkpoint passes layer_visits repeated_pass_visits distinct_cache_indices\n")
    for name, revision, digest in (RELEASE, RESEARCH):
        raw = json.loads(fetch(f"{HF}/{name}/resolve/{revision}/config.json", digest))["text_config"]
        loop = raw["loop_config"]
        variable = loop["is_varloop"]
        assert (loop["core_start"], loop["core_end"], loop["num_passes"]) == (6, 18, 3)
        assert variable == (name == RESEARCH[0])
        for passes in (1, 2, 3, 4, 5) if variable else (3,):
            config = SimpleNamespace(
                num_hidden_layers=raw["num_hidden_layers"],
                loop_num_passes=passes,
                loop_layer_index_start=loop["core_start"],
                loop_layer_index_end=loop["core_end"],
            )
            trace = trace_schedule(program, config)
            ids = [layer for layer, _ in trace]
            slots = [slot for _, slot in trace]
            assert ids == [*range(6), *(list(range(6, 18)) * passes), *range(18, 24)]
            assert sorted(slots) == list(range(12 + 12 * passes))
            repeats = sum(layer != slot for layer, slot in trace)
            assert repeats == 12 * (passes - 1)
            sys.stdout.write(f"{name} {passes} {len(trace)} {repeats} {len(set(slots))}\n")


if __name__ == "__main__":
    main()
