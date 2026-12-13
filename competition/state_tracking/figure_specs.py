"""The figures the Space draws itself: for a figure file of the gallery, the panels, marks and numbers the page
needs to draw it and to answer a pointer. Every number is read from the result files the gallery's image of the
same figure reads. A figure with no entry here is shown as its image.
"""

from .figure_gallery import FAMILY, NAMES, asked_by_listing, benchmarks, primary_gym_tasks, read

SHORT = {arm: name.split()[0] for arm, name in NAMES.items()}  # the names under a bar: Base, RL, SFT
COLOR = {"release": "base", "adapter": "rl", "supervised": "sft"}
TOKENS = "Generated tokens a reply"


def mark(name: str, full: str, color: str, value: float, form: str = "{:,.0f}") -> dict:
    """One bar: the name under it, the name the pointer's card gives it, its colour, its value and that value
    as the page shows it."""
    return {"name": name, "full": full, "color": color, "value": value, "text": form.format(value)}


def bar(arm: str, value: float, form: str = "{:,.0f}") -> dict:
    return mark(SHORT[arm], NAMES[arm], COLOR[arm], value, form)


def bars(label: str, values: dict, form: str = "{:,.0f}", top: float | None = None) -> dict:
    """One panel of bars, a bar for each model of ``values`` in the order given."""
    return {
        "type": "bars",
        "label": label,
        "top": top,
        "groups": [{"name": "", "bars": [bar(a, v, form) for a, v in values.items()]}],
    }


def grouped(label: str, names: list[str], pairs: list[list[float]], top: float | None = None) -> dict:
    """One panel with a group of two bars, base model and adapter, for each of ``names``."""
    groups = [
        {"name": name, "bars": [bar(arm, value) for arm, value in zip(("release", "adapter"), pair, strict=True)]}
        for name, pair in zip(names, pairs, strict=True)
    ]
    return {"type": "bars", "label": label, "top": top, "groups": groups}


def line(name: str, color: str, values: list[float], form: str = "{:,.0f}") -> dict:
    return {"name": name, "color": color, "values": values, "texts": [form.format(v) for v in values]}


def headline() -> list[dict]:
    pooled = read("paired-dev-1/audit.json")["pooled"]
    panels = (
        ("Mean credit", "mean_credit", "{:.3f}", 1.0),
        ("Tokens a reply", "mean_generated_tokens", "{:.0f}", None),
        ("Right of 180", "right_count", "{:.0f}", 180),
        ("Seconds a reply", "mean_seconds", "{:.1f}", None),
    )
    return [
        bars(label, {arm: pooled[arm][key] for arm in ("release", "adapter")}, form, top)
        for label, key, form, top in panels
    ]


def held_out() -> list[dict]:
    common = read("heldout-1/readout.json")["common_items"]
    arms = {"release": "release", "supervised": "sft", "adapter": "grpo"}
    return [
        bars("Right answers of 54", {arm: common[key]["exact"] for arm, key in arms.items()}, top=54),
        bars(TOKENS, {arm: common[key]["generated_tokens_mean"] for arm, key in arms.items()}),
    ]


def reward_off_task() -> list[dict]:
    primary = read("reward-transfer-1/readout.json")["primary_100"]
    order = (("Shortest first", "rl", "ordinary"), ("Permuted", "other", "permuted"))

    def panel(label, key, top=None):
        marks = [mark(name, name, color, primary[f"{arm}_{key}"]) for name, color, arm in order]
        return {"type": "bars", "label": label, "top": top, "groups": [{"name": "", "bars": marks}]}

    return [panel(TOKENS, "tokens"), panel("Right answers of 100", "right", 100)]


def saved_everywhere() -> list[dict]:
    rows = []
    for place, (name, n, arms) in enumerate(row for row in benchmarks() if row[2]["release"][1] is not None):
        saved = 100 * (1 - arms["adapter"][1] / arms["release"][1])
        rows.append(
            {
                "name": name,
                "detail": f"{arms['release'][1]:.0f} to {arms['adapter'][1]:.0f} tokens, {n} replies",
                "points": [
                    {
                        "name": "Tokens saved",
                        "color": "rl" if place < FAMILY else "soft",
                        "value": saved,
                        "text": f"{saved:.0f}%",
                    }
                ],
            }
        )
    return [
        {
            "type": "rows",
            "mark": "bar",
            "label": "Generated tokens saved",
            "low": 0,
            "high": 50,
            "unit": "%",
            "legend": [["The bin task and its variants", "rl"], ["Outside benchmarks", "soft"]],
            "rows": rows,
        }
    ]


def right_everywhere() -> list[dict]:
    rows = []
    for name, n, arms in benchmarks():
        points = [
            {
                "name": NAMES[arm],
                "color": COLOR[arm],
                "value": 100 * arms[arm][0] / n,
                "text": f"{arms[arm][0]} of {n}",
            }
            for arm in ("release", "adapter")
        ]
        rows.append(
            {
                "name": "IFEval, every instruction met" if name == "IFEval prompts" else name,
                "detail": "",
                "side": f"{arms['release'][0]} and {arms['adapter'][0]} of {n}",
                "points": points,
            }
        )
    return [
        {
            "type": "rows",
            "mark": "dots",
            "label": "Replies that are right",
            "low": 80,
            "high": 100,
            "unit": "%",
            "rows": rows,
        }
    ]


def off_task() -> list[dict]:
    wanted = ("Reasoning Gym", "CRUXEval-O", "Math problems")
    return [
        bars(
            f"{name} ({n})",
            {arm: arms[arm][1] for arm in ("release", "supervised", "adapter") if arm in arms},
            top=700,
        )
        for name, n, arms in benchmarks()
        if name in wanted
    ]


def gym_by_task() -> list[dict]:
    names, tasks = primary_gym_tasks()
    rows = []
    for task in reversed(names):
        row = tasks[task]
        points = [
            {
                "name": NAMES[arm],
                "color": COLOR[arm],
                "value": row[f"{arm}_tokens"],
                "text": f"{row[f'{arm}_tokens']:,.0f} tokens",
            }
            for arm in ("release", "adapter")
        ]
        detail = f"Right answers of 10: {row['release_right']} and {row['adapter_right']}"
        rows.append({"name": task.replace("_", " ").capitalize(), "detail": detail, "points": points})
    high = 100 * (max(max(tasks[t]["release_tokens"], tasks[t]["adapter_tokens"]) for t in names) // 100 + 1)
    return [
        {
            "type": "rows",
            "mark": "dots",
            "label": "Generated tokens a reply, by task",
            "low": 0,
            "high": high,
            "unit": "",
            "rows": rows,
        }
    ]


def longer_lists() -> list[dict]:
    data = read("mit-length-1/readout.json")
    depth, pooled = data["by_depth"], data["pooled"]
    keys = sorted(depth, key=int)
    series = [
        line(NAMES[arm], COLOR[arm], [depth[k][arm]["mean_tokens"] for k in keys]) for arm in ("release", "adapter")
    ]
    return [
        bars("Right answers of 18", {arm: pooled[arm]["right"] for arm in ("release", "adapter")}, top=18),
        {
            "type": "lines",
            "label": TOKENS,
            "x": keys,
            "xlabel": "Updates the answer depends on",
            "unit": "",
            "series": series,
        },
    ]


def two_bins() -> list[dict]:
    data = read("two-sources-1/independent_recount.json")
    keys = (("one_source", "One starting count"), ("two_sources", "Two starting counts"))
    names = [name for _, name in keys]

    def pairs(field):
        return [[data[k][arm][field] for arm in ("release", "adapter")] for k, _ in keys]

    return [
        grouped("Right answers of 40", names, pairs("replies_right"), top=40),
        grouped(TOKENS, names, pairs("mean_generated_tokens")),
    ]


def ifeval_outcomes() -> list[dict]:
    data = read("ifeval-1/readout.json")
    kinds = (
        ("met", "Every instruction met", "good"),
        ("missed", "An instruction missed", "bad"),
        ("cut_off", "Cut off at 2,048 tokens", "muted"),
    )
    rows = [
        {
            "name": NAMES[arm],
            "parts": [
                {"name": name, "color": color, "value": data[side]["by_status"][key]} for key, name, color in kinds
            ],
        }
        for arm, side in (("release", "first"), ("adapter", "second"))
    ]
    return [{"type": "stack", "label": "80 IFEval prompts", "rows": rows}]


def without_writing() -> list[dict]:
    arms = read("silent-rl-1/readout.json")["arms"]
    order = (
        ("release", NAMES["release"], "base"),
        ("sft", "Trained on answers, SFT", "sft"),
        ("grpo", "Trained on answers, RL", "alt"),
    )
    lengths = sorted(arms["release"]["by_length"], key=int)
    series = [
        line(name, color, [100 * arms[key]["by_length"][k]["right"] for k in lengths], "{:.0f}%")
        for key, name, color in order
    ]
    return [
        {
            "type": "lines",
            "label": "Direct answers that are right",
            "x": lengths,
            "xlabel": "Updates in the chain",
            "unit": "%",
            "top": 100,
            "series": series,
        }
    ]


def new_arithmetic() -> list[dict]:
    row = read("arithmetic-transfer/readout.json")["heldout_vs_release"]["absent"]
    sides = {"release": "comparison", "adapter": "grpo"}
    return [
        bars(
            f"Right answers of {row['matched']}",
            {arm: row[key]["right"] for arm, key in sides.items()},
            top=row["matched"],
        ),
        bars(TOKENS, {arm: row[key]["mean_tokens"] for arm, key in sides.items()}),
    ]


def any_bin() -> list[dict]:
    names, right, tokens = asked_by_listing()
    return [grouped("Right answers of 36", names, right, top=36), grouped(TOKENS, names, tokens)]


def direct_answers() -> list[dict]:
    ladder = read("probe-st-2/readout.json")["request_2_ladder"]
    lengths = sorted(ladder, key=int)
    series = [line(NAMES["release"], "base", [100 * ladder[k]["right"] for k in lengths], "{:.0f}%")]
    return [
        {
            "type": "lines",
            "label": "Direct answers that are right",
            "x": lengths,
            "xlabel": "Updates in the chain",
            "unit": "%",
            "top": 100,
            "series": series,
        }
    ]


SPECS = {
    "01-headline": headline,
    "07-held-out": held_out,
    "10-reward-assignment-off-task": reward_off_task,
    "13-tokens-saved-every-test": saved_everywhere,
    "14-right-answers-every-test": right_everywhere,
    "15-off-task-tokens": off_task,
    "16-reasoning-gym-by-task": gym_by_task,
    "18-lists-of-24-steps": longer_lists,
    "19-sum-of-two-bins": two_bins,
    "20-ifeval-outcomes": ifeval_outcomes,
    "22-answering-without-writing": without_writing,
    "25-new-arithmetic": new_arithmetic,
    "31-asking-about-any-bin": any_bin,
    "32-direct-answers": direct_answers,
}


def panels_of(file: str) -> list[dict] | None:
    """The panels of the gallery figure ``file``, or None when the page shows that figure as its image."""
    build = SPECS.get(file.removesuffix(".png"))
    return build() if build else None
