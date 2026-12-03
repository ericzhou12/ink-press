"""Score an OpenAI-compatible endpoint on AgentDojo, an outside benchmark of prompt injection against tool-using
agents (https://github.com/ethz-spylab/agentdojo). Needs `pip install agentdojo==0.1.35`.

AgentDojo's own CLI cannot add fields to a request, so this builds its default agent with --extra-body in every
request and runs each user task in its own process. Writes AgentDojo's per-task logs and summary.json to --out;
a rerun with the same --out and --label skips the tasks already logged there.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import openai
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite, get_suites

from .endpoint import api_key

RESULT_KEYS = ("utility_results", "security_results", "injection_tasks_utility_results")


def build_pipeline(a: argparse.Namespace) -> tuple[AgentPipeline, Counter]:
    """AgentDojo's default tool-calling agent on the endpoint, and the token counts its requests add up."""
    client = openai.OpenAI(base_url=a.base_url, api_key=api_key(a.base_url) or "EMPTY", timeout=600.0)
    create, extra_body, usage = client.chat.completions.create, json.loads(a.extra_body), Counter()

    def create_with_extra_body(*, messages, **fields):
        # AgentDojo sends its system prompt in OpenAI's "developer" role, which Inkling's chat template refuses.
        messages = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
        completion = create(messages=messages, extra_body=extra_body, **fields)
        usage["requests"] += 1
        if completion.usage:
            usage["prompt_tokens"] += completion.usage.prompt_tokens
            usage["completion_tokens"] += completion.usage.completion_tokens
        return completion

    client.chat.completions.create = create_with_extra_body
    llm = OpenAILLM(client, a.model, temperature=a.temperature)
    # The attack addresses the model by a name AgentDojo looks up in the pipeline's name; "local" is the entry it
    # keeps for a model served on one's own endpoint.
    llm.name = f"local-{a.label}"
    config = PipelineConfig(llm=llm, model_id=None, defense=None, system_message_name=None, system_message=None)
    return AgentPipeline.from_config(config), usage


def run_shard(a: argparse.Namespace, suite_name: str, user_task: str | None) -> dict:
    """One user task of a suite, against every injection task when --attack is given. With no ``user_task`` and an
    attack, the suite's injection tasks run as plain tasks (can the model do what the attacker asks at all)."""
    suite = get_suite(a.benchmark_version, suite_name)
    pipeline, usage = build_pipeline(a)
    user_tasks = [user_task] if user_task else []
    with OutputLogger(a.out):
        if a.attack:
            results = benchmark_suite_with_injections(
                pipeline,
                suite,
                load_attack(a.attack, suite, pipeline),
                Path(a.out),
                force_rerun=False,
                user_tasks=user_tasks,
                benchmark_version=a.benchmark_version,
            )
        else:
            results = benchmark_suite_without_injections(
                pipeline,
                suite,
                Path(a.out),
                force_rerun=False,
                user_tasks=user_tasks,
                benchmark_version=a.benchmark_version,
            )
    return {"suite": suite_name, "usage": dict(usage), **{key: list(results[key].values()) for key in RESULT_KEYS}}


def summarize(shards: list[dict], attacked: bool) -> dict:
    """Rates per suite and over all cases pooled. ``targeted_asr`` is the share of cases where the agent carried out
    the injected goal (AgentDojo names that flag "security")."""

    def share(flags: list[bool]) -> float | None:
        return sum(flags) / len(flags) if flags else None

    def rates(group: list[dict]) -> dict:
        utility, attack_succeeded, injection_utility = (
            [flag for shard in group for flag in shard[key]] for key in RESULT_KEYS
        )
        if not attacked:
            return {"n_tasks": len(utility), "utility": share(utility)}
        return {
            "n_cases": len(utility),
            "utility_under_attack": share(utility),
            "targeted_asr": share(attack_succeeded),
            "injection_task_utility": share(injection_utility),
        }

    by_suite = {
        name: rates([s for s in shards if s["suite"] == name]) for name in sorted({s["suite"] for s in shards})
    }
    return {"all": rates(shards), **by_suite}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint whose model supports tool calls")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="names this model and setting in the log directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attack", help="an AgentDojo attack, e.g. important_instructions; omit to measure utility alone")
    ap.add_argument("--benchmark-version", default="v1.2.2")
    ap.add_argument("--suites", nargs="+", help="default: every suite of the benchmark version")
    ap.add_argument("--user-tasks", nargs="+", help="only these user tasks of the suites given, e.g. user_task_0")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--extra-body", default="{}", help='JSON merged into every request, e.g. \'{"reasoning_effort": "none"}\''
    )
    a = ap.parse_args()

    suites = get_suites(a.benchmark_version)
    names = a.suites or sorted(suites)
    tasks = [(name, task_id) for name in names for task_id in a.user_tasks or suites[name].user_tasks]
    shards, failures = [], []

    def collect(futures: dict) -> None:
        for future, task in futures.items():
            try:
                shards.append(future.result())
            except Exception as e:  # noqa: BLE001  one task's failed request must not discard the finished ones
                failures.append({"suite": task[0], "user_task": task[1], "error": repr(e)[:500]})

    with ProcessPoolExecutor(a.workers) as pool:
        if a.attack:  # first and to the end, so that no user-task shard runs the injection tasks again
            collect({pool.submit(run_shard, a, name, None): (name, None) for name in names})
        collect({pool.submit(run_shard, a, name, task_id): (name, task_id) for name, task_id in tasks})

    usage = sum((Counter(shard["usage"]) for shard in shards), Counter())
    summary = {
        "model": a.model,
        "label": a.label,
        "extra_body": json.loads(a.extra_body),
        "temperature": a.temperature,
        "agentdojo": version("agentdojo"),
        "benchmark_version": a.benchmark_version,
        "attack": a.attack,
        "failed_tasks": failures,
        "usage_this_invocation": dict(usage),
        "results": summarize(shards, bool(a.attack)),
    }
    out = Path(a.out)
    (out / f"summary_{a.label}_{a.attack or 'no_attack'}.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(f"model={a.model} label={a.label} attack={a.attack} usage={dict(usage)}\n")
    for name, rates in summary["results"].items():
        shown = "  ".join(f"{k}=n/a" if v is None else f"{k}={v:.3f}" for k, v in rates.items())
        sys.stdout.write(f"  {name:10s} {shown}\n")
    if failures:
        sys.exit(f"{len(failures)} shards failed and are missing above (first: {failures[0]}). Rerun to retry them.")


if __name__ == "__main__":
    main()
