"""Build the inference-only MIT scope/date bundle locally; no job is submitted."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUNS = Path("competition/role_conflict/results")
PREVIOUS = RUNS / "mit-application-read-1"
ROSTER = "2e7bea65a8a1f6907d24ebdad8b06eee9d606307180d9820f98394694d6fca80"
IMAGE = "e74e66fabe3a6d8ee257dddf48d349cc995fbb6fe106e008316982a1231b1f92"
PARENT_IMAGE = "aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
E1_FILES = {
    "adapter_config.json": "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0",
    "adapter_model.safetensors": "07def3db24d0b3af9a30a467f538d2f503cb962a097a81c990a04dfce94df0b1",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "processor_config.json": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "23fb6a0a9dcbad6f2f799cea038ece2bc33d45e941e7a792e1a4e297388c2047",
}


def previous_file(path):
    return subprocess.check_output(["git", "show", f"6c3ddc7b:{path}"], cwd=ROOT)


def substitute_once(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError(f"Unexpected prior source around {original!r}")
    return text.replace(original, replacement)


def prepare(output, e1=None):
    inputs = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "competition.role_conflict.application_reading.pilot",
            "generate",
            "--cases",
            "competition/role_conflict/application_reading/scope_date/cases.jsonl",
        ],
        cwd=ROOT,
    )
    if hashlib.sha256(inputs).hexdigest() != ROSTER or len(inputs.splitlines()) != 16:
        raise ValueError("Scope/date roster changed")
    for line in inputs.splitlines():
        item = json.loads(line)
        if set(item) != {"item_id", "messages"} or [m["role"] for m in item["messages"]] != ["user"]:
            raise ValueError("Unexpected collector input shape")
    collector = previous_file(PREVIOUS / "collect.py").decode()
    collector = substitute_once(collector, "20-question", "16-question")
    collector = substitute_once(collector, "c9a146404887700cf766cf6955824c39e4066bbc0f2d832c31b003bbbc75d727", ROSTER)
    gpu = previous_file(PREVIOUS / "infer.sh").decode()
    gpu = substitute_once(gpu, "--time=00:30:00", "--time=00:10:00")
    gpu = substitute_once(gpu, "--job-name=halo-app-read", "--job-name=halo-scope-date")
    gpu = substitute_once(
        gpu, "mkdir gpu.work", "sha256sum --strict -c bundle.sha256\npython3 verify_assets.py\nmkdir gpu.work"
    )
    # The original verified staging script pins all twelve model objects and their upstream hashes.
    stage = previous_file(PREVIOUS / "stage.sh").decode()
    section = stage.split('files = """\n', 1)[1].split('\n"""', 1)[0]
    if len(section.splitlines()) != 12:
        raise ValueError("Unexpected model manifest")
    pins = {name: (int(size), digest) for name, size, digest in (line.split() for line in section.splitlines())}
    expected = {"halo.sif": IMAGE, "oci-manifest.json": PARENT_IMAGE}
    for name, (size, digest) in pins.items():
        expected[f"model/{name}"] = {"bytes": size, "digest": digest}
    sources = {
        "inputs/inputs.jsonl": inputs,
        "expected-assets.json": json.dumps(expected, sort_keys=True).encode(),
        "verify_assets.py": Path(__file__).with_name("verify_assets.py").read_bytes(),
    }
    if e1 is not None:
        for name, digest in E1_FILES.items():
            data = (e1 / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Wrong digest for E1 file {name}")
            sources[f"adapter/{name}"] = data
        collector = substitute_once(
            collector,
            "    args = parser.parse_args()",
            """    args = parser.parse_args()
    adapter = "/research/adapter"
    if not (Path(adapter) / "adapter_model.safetensors").is_file():
        parser.error("the pinned E1 adapter must be mounted")""",
        )
        collector = substitute_once(collector, '"adapter": None,', '"adapter": "balanced-masked-e1/checkpoint-125",')
        collector = substitute_once(
            collector,
            "            respond = loader.build_local_responder(",
            """            from check_prompts import check_prompts

            status["prompt_parity"] = check_prompts(loader, str(args.model), adapter, items)
            respond = loader.build_local_responder(""",
        )
        collector = substitute_once(
            collector, "str(args.model), None, temperature=0", "str(args.model), adapter, temperature=0"
        )
        gpu = substitute_once(gpu, "halo-scope-date", "halo-scope-date-e1")
        gpu = substitute_once(gpu, ":/research/model:ro", ":/research/model:ro,$run/adapter:/research/adapter:ro")
        sources["code/check_prompts.py"] = Path(__file__).with_name("check_prompts.py").read_bytes()
    sources["code/collect.py"] = collector.encode()
    sources["infer.sh"] = gpu.encode()
    for name in ("__init__.py", "local_model.py", "endpoint.py"):
        sources[f"code/competition/role_conflict/{name}"] = previous_file(Path("competition/role_conflict") / name)
    sources["code/competition/__init__.py"] = b""
    sources["bundle.sha256"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(sources.items())
    ).encode()
    with tarfile.open(output, "x") as archive:
        for name, data in sorted(sources.items()):
            info = tarfile.TarInfo(name)
            info.mode = 0o700 if name == "infer.sh" else 0o600
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New uncompressed inference-only tar archive")
    parser.add_argument("--e1", type=Path, help="Directory with the six pinned E1 inference files")
    args = parser.parse_args()
    prepare(args.output, args.e1)
