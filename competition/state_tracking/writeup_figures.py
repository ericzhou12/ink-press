"""Render three private research figures from the archived Inkling comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

from .budget_frontier import LIMIT, archive, frontier

ROOT = Path(__file__).parent / "results"
PINS = {
    "dev-budget-frontier/summary": "7b17f9b8a082358581333f3b3f8e0048e9f1cce88927cb5fd3415790ead567b5",
    "paired-dev-1/audit": "044f693dc32a7c49e617829879633d8ec34173130c5af742954d56146f9234a0",
    "rank-direction-1/readout": "047d5191fb95990ddb516541b3fe11d4743462e93909ad90f5247c50ce65f933",
    "heldout-1/readout": "45986c72e903dc8e972f5d93a81a5b028fe1c6fa479c104131f512cfd00b65cd",
    "gym-transfer-1/readout": "ca5f21a904e69468a8e354e065014ec8884f7075c5632bf42a4995826f686c2d",
    "gym-sft-1/readout": "e16c2be362640a2bff87a05f5f450d0e5786a880e9170ca040b66c1f43518841",
    "crux-o-2/readout": "2df383e66111ef2aa5e779d956eb343bf059cc7536a8a41c68f03e0eeb5c6a92",
    "math-guard-1/readout": "9037593d9c00a6a56c8a7821a7e99be59bfa986b916ebfcc798bd3d8dfe02d86",
}

INK, MID, GRID = "#142947", "#486078", "#D9E2E8"
TEAL, NAVY, GOLD = "#007766", "#355383", "#AC501B"


def frozen(key):
    raw = (ROOT / f"{key}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError(f"Changed figure source: {key}")
    return json.loads(raw)


def curves():
    items, models = archive()
    summary = frozen("dev-budget-frontier/summary")["release_comparison"]
    audit = frozen("paired-dev-1/audit")["pooled"]
    result = []
    for model, side, label in (("release", "baseline", "release"), ("e-grpo-1", "grpo", "adapter")):
        rows = models[model]
        counts, stats = frontier(items, rows, rows.keys())
        if (
            len(rows) != 180
            or json.loads(json.dumps(stats)) != summary[side]
            or counts[-1] != audit[label]["right_count"]
            or stats["mean_tokens"] != audit[label]["mean_generated_tokens"]
        ):
            raise ValueError("Budget curve differs from the frozen comparison")
        result.append(counts)
    return result


def tasks():
    """Each row's release, supervised and GRPO points as (mean generated tokens, right, graded). The supervised
    point is None where no supervised adapter answered the row's questions."""
    h = frozen("heldout-1/readout")["common_items"]
    g = frozen("gym-transfer-1/readout")["primary_100"]
    s = frozen("gym-sft-1/readout")["primary_100"]
    c = frozen("crux-o-2/readout")["readout"]["arms"]
    m = frozen("math-guard-1/readout")
    if (s["grpo_tokens"], s["grpo_right"], s["questions"]) != (
        g["adapter_tokens"],
        g["adapter_right"],
        g["questions"],
    ):
        raise ValueError("The supervised control was not read against the Gym comparison's adapter replies")
    held = [(h[k]["generated_tokens_mean"], h[k]["exact"], h[k]["graded"]) for k in ("release", "sft", "grpo")]
    gym = [(g[k + "_tokens"], g[k + "_right"], g["questions"]) for k in ("release", "adapter")]
    crux = [(c[k]["generated_tokens"], c[k]["correct"], c[k]["graded"]) for k in ("release", "grpo")]
    math = [
        (a["mean_generated_tokens"], round(a["right"] * a["graded"]), a["graded"])
        for a in (m["release"]["all"], m["e-grpo-1"]["all"])
    ]
    return [
        ("Inventory", held),
        ("Reasoning Gym", [gym[0], (s["sft_tokens"], s["sft_right"], s["questions"]), gym[1]]),
        ("CRUXEval-O", [crux[0], None, crux[1]]),
        ("Math", [math[0], None, math[1]]),
    ]


def canvas(plt, number, title, note):
    fig = plt.figure(figsize=(11, 5.9), facecolor="white")
    fig.text(0.055, 0.922, f"INKLING 2 MINI     /     {number}", color=TEAL, weight="bold", size=11)
    fig.text(0.055, 0.83, title, size=21, weight="bold", color=INK)
    fig.text(0.055, 0.768, note, size=12, color=MID)
    return fig


def axes(fig, box, maximum, ticks, xlabel):
    ax = fig.add_axes(box, xlim=(0, maximum), xticks=ticks)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MID, length=0, pad=7, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel(xlabel, size=11, color=MID, labelpad=9)
    return ax


def budget(plt):
    base, rl = curves()
    fig = canvas(
        plt,
        "01    /    DEVELOPMENT",
        "Correct answers by generated-token threshold",
        "60 inventory questions × 3 sampling seeds. Each model had 180 attempts and a 768-token limit.",
    )
    ax = axes(fig, [0.094, 0.226, 0.55, 0.43], LIMIT, range(0, LIMIT + 1, 128), "Generated tokens per reply")
    ax.set(ylim=(-3, 185), yticks=range(0, 181, 45))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_title("Correct attempts", loc="left", size=11, color=MID, pad=11)
    ax.axvline(256, color=MID, lw=1.1)
    for vals, color, ls, marker in ((base, NAVY, "--", "s"), (rl, TEAL, "-", "o")):
        ax.step(range(LIMIT + 1), vals, where="post", color=color, lw=2.5, ls=ls)
        ax.plot(256, vals[256], marker, color=color, ms=9, mec="white", mew=1.5)
    for y, cap in ((0.62, 256), (0.36, 768)):
        fig.text(0.705, y, f"Within {cap} tokens", size=13, weight="bold", color=INK)
        for dy, name, vals, col in ((0.073, "Offline GRPO", rl, TEAL), (0.137, "Release", base, NAVY)):
            fig.text(0.705, y - dy, name, size=12, color=col)
            fig.text(0.941, y - dy, str(vals[cap]), size=14, weight="bold", color=col, ha="right")
    fig.text(
        0.055,
        0.055,
        "Thresholds are retrospective. A reply counts only if it finished correctly by that token.",
        size=11,
        color=MID,
    )
    return fig


def rewards(plt):
    data = frozen("rank-direction-1/readout")
    fig = canvas(
        plt,
        "02    /    REWARD ASSIGNMENT",
        "Reward assignment and response length",
        "Three GRPO runs used the same 2,256 replies. Only the rewards among correct replies changed.",
    )
    ax = axes(fig, [0.252, 0.234, 0.425, 0.422], 650, [0, 150, 300, 450, 600], "Mean generated tokens")
    ax.set(
        ylim=(-0.52, 2.52), yticks=[2, 1, 0], yticklabels=["Shorter preferred", "Rewards shuffled", "Longer preferred"]
    )
    ax.tick_params(axis="y", colors=INK, labelsize=12, pad=13)
    columns = [0.753, 0.84, 0.938]
    for x, name in zip(columns, ["Correct", "Cutoffs", "Shared¹"], strict=True):
        fig.text(x, 0.682, name, size=11, color=MID, ha="right", weight="bold")
    for y, name, col in [(2, "ordinary", TEAL), (1, "permuted", NAVY), (0, "reversed", GOLD)]:
        arm = data["arms"][name]
        n = arm["mean_tokens"]
        ax.barh(y, n, height=0.42, color=col)
        ax.text(n - 12, y, f"{n:.0f}", color="white", ha="right", va="center", weight="bold", size=13)
        for x, value in zip(
            columns,
            [f"{arm['right']}/{data['triplets']}", arm["cutoffs"], f"{arm['mean_tokens_common_correct']:.0f}"],
            strict=True,
        ):
            fig.text(x, 0.234 + 0.422 * (y + 0.52) / 3.04, str(value), size=13, ha="right", va="center", color=INK)
    fig.text(
        0.055,
        0.073,
        "¹ Mean tokens on the 45 questions all three solved. Each run used a 768-token limit.",
        size=11,
        color=MID,
    )
    fig.text(
        0.055, 0.03, "Development only. One training seed, one shuffle and one sampling seed.", size=11, color=MID
    )
    return fig


def transfer(plt):
    fig = canvas(
        plt,
        "03    /    PAIRED EVALUATIONS",
        "Generated tokens and correct answers by task",
        "One sampling seed per comparison. Means include mistakes and cutoffs. Compare models within each row.",
    )
    ax = axes(fig, [0.238, 0.243, 0.436, 0.404], 750, [0, 150, 300, 450, 600, 750], "Mean generated tokens")
    rows = tasks()
    ax.set(ylim=(-0.6, 3.6), yticks=[3, 2, 1, 0], yticklabels=[k for k, _ in rows])
    ax.tick_params(axis="y", labelsize=12, colors=INK, pad=13)
    fig.text(0.84, 0.704, "Correct answers", ha="center", weight="bold", size=12, color=INK)
    columns = [(0.757, "■ Release", NAVY, "s"), (0.84, "▲ SFT", GOLD, "^"), (0.923, "● GRPO", TEAL, "o")]
    for x, name, col, _ in columns:
        fig.text(x, 0.654, name, size=11, color=col, ha="center", weight="bold")
    for y, (_, points) in zip([3, 2, 1, 0], rows, strict=True):
        tokens = [point[0] for point in points if point]
        ax.plot([min(tokens), max(tokens)], [y, y], lw=3.2, color="#ADBDC9", solid_capstyle="round")
        places = [(22, 0, "left", "center"), (0, 0.33, "center", "center"), (-22, 0, "right", "center")]
        for point, (x, _, col, marker), (dx, dy, ha, va) in zip(points, columns, places, strict=True):
            height = 0.243 + 0.404 * (y + 0.6) / 4.2
            if point is None:
                fig.text(x, height, "not run", size=10.6, color=MID, ha="center", va="center")
                continue
            n, k, total = point
            ax.plot(n, y, marker, ms=9, color=col, mec="white", mew=1)
            ax.text(n + dx, y + dy, f"{n:.0f}", va=va, ha=ha, color=col, size=12, weight="bold")
            fig.text(x, height, f"{k}/{total}", size=13, color=col, ha="center", va="center")
    fig.text(
        0.055,
        0.082,
        "Inventory: 54 of 60 held-out pairs after timeouts. Gym: without its 20 controls. SFT is the supervised adapter.",
        size=10.6,
        color=MID,
    )
    fig.text(
        0.055,
        0.038,
        "Caps were 768 for inventory and code, 1,536 for Gym and 2,048 for math. Equal counts can hide different errors.",
        size=10.6,
        color=MID,
    )
    return fig


def render(folder):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    folder.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        for build in (budget, rewards, transfer):
            fig = build(plt)
            fig.savefig(folder / f"{build.__name__}.png", dpi=160, metadata={"Software": "Halo state tracking"})
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
