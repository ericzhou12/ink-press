"""The numbers the writeup may quote, each tied to the audited result file and field it is read from.

Run: python -m competition.state_tracking.writeup_numbers   (checks every number against its file, prints the sheet)
"""

import json
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

RESULTS = Path(__file__).parent / "results"
SHEET = Path(__file__).with_name("writeup-numbers.md")
DEV = ("paired-dev-1/audit.json", "pooled")
HELD = ("heldout-1/readout.json", "common_items")
RANK = ("rank-direction-1/readout.json",)
GYM = ("gym-transfer-1/readout.json", "primary_100")
CRUX = ("crux-o-2/readout.json", "readout")
MATH = ("math-guard-1/readout.json",)
REWARD = ("reward-transfer-1/readout.json", "primary_100")
SFT = ("gym-sft-1/readout.json", "primary_100")
BUDGET = ("dev-budget-frontier/summary.json",)
LENGTH = ("mit-length-1/readout.json", "pooled")
WRITTEN = ("written-updates/readout.json", "heldout-1", "first", "arms", "e-grpo-1")
STABLE = ("seed-stability-1/readout.json",)
NOVEL = ("arithmetic-transfer/readout.json",)
TWO = ("two-sources-1/independent_recount.json",)
IFEVAL = ("ifeval-1/readout.json",)
SWITCH = ("query-switch-1/readout.json",)
EXAMPLE = ("query-switch-1/example.json",)
ROUNDING = ("adapter-geometry/rounding.json", "groups", "all")
ROUNDING_CHECK = ("adapter-geometry/rounding-check.json", "groups")
LADDER = ("probe-st-2/readout.json", "request_2_ladder")
CONTROLS = ("../../role_conflict/results/general-controls-1/paired_e-grpo-1.json",)
CLAIMS = (
    "1. Trained task, three sampling seeds on 60 questions, one training seed",
    "2. Held-out questions of the trained task, one sampling seed",
    "3. The reward's assignment sets the length on the task, training seed 2",
    "4. Off the task, the adapter against the release, one seed each",
    "5. Off the task, the reward's assignment moves length, training seed 2",
    "6. Against supervised training",
    "7. What guards against a wider reading",
    "8. Method and reproduction",
    "9. Three training seeds on 36 new questions of the trained task, sampling seed 0",
    "10. Questions that ask for the sum of two bins, ten programs, sampling seed 0",
    "11. Instruction following on 80 IFEval prompts, minimal effort, sampling seed 0",
    "12. Changing the queried bin on 18 fresh histories, sampling seed 0",
)


class Number(NamedTuple):
    """One quotable number: the claim it belongs to, what it is, where it is stored (a file under results/, then
    the keys down to it) and how it is shown, which is the stored value rounded to ``digits``."""

    claim: int
    label: str
    source: tuple
    shown: float | int | bool
    digits: int = 0


class Saving(NamedTuple):
    """A percentage the writeup may quote for tokens saved: one less the first stored value over the second."""

    claim: int
    label: str
    less: tuple
    more: tuple
    percent: int | float
    digits: int = 0


NUMBERS = (
    Number(1, "release, right of 180", (*DEV, "release", "right_count"), 177),
    Number(1, "adapter, right of 180", (*DEV, "adapter", "right_count"), 179),
    Number(1, "release, replies cut off of 180", (*DEV, "release", "cut_off"), 3),
    Number(1, "adapter, replies cut off of 180", (*DEV, "adapter", "cut_off"), 0),
    Number(1, "release, score", (*DEV, "release", "mean_credit"), 0.496, 3),
    Number(1, "adapter, score", (*DEV, "adapter", "mean_credit"), 0.701, 3),
    Number(1, "score difference, paired", (*DEV, "paired", "difference"), 0.205, 3),
    Number(1, "score difference, interval low", (*DEV, "paired", "interval", 0), 0.1697, 4),
    Number(1, "score difference, interval high", (*DEV, "paired", "interval", 1), 0.2363, 4),
    Number(1, "release, mean generated tokens", (*DEV, "release", "mean_generated_tokens"), 387.13, 2),
    Number(1, "adapter, mean generated tokens", (*DEV, "adapter", "mean_generated_tokens"), 226.62, 2),
    Number(1, "release, mean seconds a reply", (*DEV, "release", "mean_seconds"), 69.75, 2),
    Number(1, "adapter, mean seconds a reply", (*DEV, "adapter", "mean_seconds"), 47.73, 2),
    Number(2, "questions all three models answered", (*HELD, "release", "graded"), 54),
    Number(2, "release, right of 54", (*HELD, "release", "exact"), 49),
    Number(2, "supervised adapter, right of 54", (*HELD, "sft", "exact"), 51),
    Number(2, "adapter, right of 54", (*HELD, "grpo", "exact"), 54),
    Number(2, "release, mean generated tokens", (*HELD, "release", "generated_tokens_mean"), 453),
    Number(2, "supervised adapter, mean generated tokens", (*HELD, "sft", "generated_tokens_mean"), 398),
    Number(2, "adapter, mean generated tokens", (*HELD, "grpo", "generated_tokens_mean"), 250),
    Number(
        2,
        "adapter less release, score",
        ("heldout-1/readout.json", "paired", "grpo_vs_release", "difference"),
        0.2635,
        4,
    ),
    Number(3, "questions", (*RANK, "triplets"), 60),
    Number(3, "short-first, right", (*RANK, "arms", "ordinary", "right"), 59),
    Number(3, "permuted, right", (*RANK, "arms", "permuted", "right"), 59),
    Number(3, "reversed, right", (*RANK, "arms", "reversed", "right"), 46),
    Number(3, "short-first, mean generated tokens", (*RANK, "arms", "ordinary", "mean_tokens"), 222),
    Number(3, "permuted, mean generated tokens", (*RANK, "arms", "permuted", "mean_tokens"), 393),
    Number(3, "reversed, mean generated tokens", (*RANK, "arms", "reversed", "mean_tokens"), 594),
    Number(
        3,
        "short-first less permuted, score",
        (*RANK, "differences", "ordinary_minus_permuted", "credit", "difference"),
        0.2104,
        4,
    ),
    Number(
        3, "its interval, low", (*RANK, "differences", "ordinary_minus_permuted", "credit", "interval", 0), 0.1598, 4
    ),
    Number(
        3, "its interval, high", (*RANK, "differences", "ordinary_minus_permuted", "credit", "interval", 1), 0.2635, 4
    ),
    Number(4, "Reasoning Gym: release, right of 100", (*GYM, "release_right"), 95),
    Number(4, "Reasoning Gym: adapter, right of 100", (*GYM, "adapter_right"), 95),
    Number(4, "Reasoning Gym: right for the release alone", (*GYM, "only_release_right"), 3),
    Number(4, "Reasoning Gym: right for the adapter alone", (*GYM, "only_adapter_right"), 3),
    Number(4, "Reasoning Gym: release, mean generated tokens", (*GYM, "release_tokens"), 471),
    Number(4, "Reasoning Gym: adapter, mean generated tokens", (*GYM, "adapter_tokens"), 354),
    Number(4, "Reasoning Gym: token difference", (*GYM, "token_difference"), -117),
    Number(4, "Reasoning Gym: its interval, low", (*GYM, "token_difference_interval", 0), -175),
    Number(4, "Reasoning Gym: its interval, high", (*GYM, "token_difference_interval", 1), -65),
    Number(4, "CRUXEval-O: questions", (*CRUX, "arms", "release", "graded"), 64),
    Number(4, "CRUXEval-O: release, right", (*CRUX, "arms", "release", "correct"), 59),
    Number(4, "CRUXEval-O: adapter, right", (*CRUX, "arms", "grpo", "correct"), 60),
    Number(4, "CRUXEval-O: release, mean generated tokens", (*CRUX, "arms", "release", "generated_tokens"), 389),
    Number(4, "CRUXEval-O: adapter, mean generated tokens", (*CRUX, "arms", "grpo", "generated_tokens"), 288),
    Number(4, "Math: problems", (*MATH, "release", "all", "graded"), 50),
    Number(4, "Math: release, share right", (*MATH, "release", "all", "right"), 0.9, 2),
    Number(4, "Math: adapter, share right", (*MATH, "e-grpo-1", "all", "right"), 0.92, 2),
    Number(4, "easy controls: release, passed of 100", (*CONTROLS, "strict", "overall", "release_pass"), 100),
    Number(4, "easy controls: adapter, passed of 100", (*CONTROLS, "strict", "overall", "candidate_pass"), 100),
    Number(4, "Math: release, mean generated tokens", (*MATH, "release", "all", "mean_generated_tokens"), 665),
    Number(4, "Math: adapter, mean generated tokens", (*MATH, "e-grpo-1", "all", "mean_generated_tokens"), 537),
    Number(5, "short-first, right of 100", (*REWARD, "ordinary_right"), 99),
    Number(5, "permuted, right of 100", (*REWARD, "permuted_right"), 97),
    Number(5, "short-first, mean generated tokens", (*REWARD, "ordinary_tokens"), 323),
    Number(5, "permuted, mean generated tokens", (*REWARD, "permuted_tokens"), 470),
    Number(5, "token difference", (*REWARD, "token_difference"), -147),
    Number(5, "its interval, low", (*REWARD, "token_difference_interval", 0), -193),
    Number(5, "its interval, high", (*REWARD, "token_difference_interval", 1), -105),
    Number(5, "short-first, right within 768 tokens", (*REWARD, "right_within_768_tokens", "ordinary"), 95),
    Number(5, "permuted, right within 768 tokens", (*REWARD, "right_within_768_tokens", "permuted"), 83),
    Number(5, "registered test passed", (*REWARD, "passed"), True),
    Number(
        6,
        "held-out pairs with the supervised adapter",
        ("heldout-1/readout.json", "paired", "grpo_vs_sft", "both_graded"),
        56,
    ),
    Number(
        6,
        "held-out: adapter less supervised, score",
        ("heldout-1/readout.json", "paired", "grpo_vs_sft", "difference"),
        0.1893,
        4,
    ),
    Number(
        6, "held-out: its interval, low", ("heldout-1/readout.json", "paired", "grpo_vs_sft", "interval", 0), 0.1395, 4
    ),
    Number(
        6,
        "held-out: its interval, high",
        ("heldout-1/readout.json", "paired", "grpo_vs_sft", "interval", 1),
        0.2469,
        4,
    ),
    Number(6, "Reasoning Gym: adapter, right of 100", (*SFT, "grpo_right"), 95),
    Number(6, "Reasoning Gym: supervised adapter, right of 100", (*SFT, "sft_right"), 98),
    Number(6, "Reasoning Gym: right for the supervised adapter alone", (*SFT, "only_sft_right"), 4),
    Number(6, "Reasoning Gym: right for the adapter alone", (*SFT, "only_grpo_right"), 1),
    Number(6, "Reasoning Gym: supervised adapter, mean generated tokens", (*SFT, "sft_tokens"), 419),
    Number(6, "Reasoning Gym: token difference, adapter less supervised", (*SFT, "token_difference"), -65),
    Number(6, "Reasoning Gym: its interval, low", (*SFT, "token_difference_interval", 0), -105),
    Number(6, "Reasoning Gym: its interval, high", (*SFT, "token_difference_interval", 1), -24),
    Number(6, "Reasoning Gym: registered test passed", (*SFT, "passed"), False),
    Number(
        6,
        "development, right within 256 tokens of 180: release",
        (*BUDGET, "release_comparison", "baseline", "correct_at_cap", "256"),
        17,
    ),
    Number(
        6,
        "development, right within 256 tokens of 180: adapter",
        (*BUDGET, "release_comparison", "grpo", "correct_at_cap", "256"),
        145,
    ),
    Number(
        6,
        "development seed 0, right within 256 of 60: best-reply supervised",
        (*BUDGET, "sft_comparison_seed_zero", "baseline", "correct_at_cap", "256"),
        9,
    ),
    Number(
        6,
        "development seed 0, right within 256 of 60: scratchpad supervised",
        (*BUDGET, "scratchpad_comparisons_seed_zero", "c1-sft-2", "baseline", "correct_at_cap", "256"),
        58,
    ),
    Number(
        6,
        "development seed 0, right within 256 of 60: adapter",
        (*BUDGET, "sft_comparison_seed_zero", "grpo", "correct_at_cap", "256"),
        48,
    ),
    Number(7, "24-step lists: release, right of 18", (*LENGTH, "release", "right"), 18),
    Number(7, "24-step lists: adapter, right of 18", (*LENGTH, "adapter", "right"), 17),
    Number(7, "24-step lists: release, mean generated tokens", (*LENGTH, "release", "mean_tokens"), 668),
    Number(7, "24-step lists: adapter, mean generated tokens", (*LENGTH, "adapter", "mean_tokens"), 351),
    Number(7, "held-out steps with every updated number written", (*WRITTEN, "all", "hits"), 635),
    Number(7, "held-out steps", (*WRITTEN, "all", "steps"), 648),
    Number(
        7,
        "steps the answer does not depend on, with every updated number written",
        (*WRITTEN, "off_path", "hits"),
        299,
    ),
    Number(7, "steps the answer does not depend on", (*WRITTEN, "off_path", "steps"), 308),
)
NUMBERS += (
    Number(
        7,
        "a separate adapter trained on the answer alone: registered bar met",
        ("silent-rl-1/readout.json", "registered_bar", "met", "grpo"),
        False,
    ),
    Number(
        7,
        "that separate adapter: share right without writing at 4 steps, less the release",
        ("silent-rl-1/readout.json", "paired_difference_in_share_right", "grpo minus release", "4", "difference"),
        -0.02,
        2,
    ),
    Number(
        7,
        "that separate adapter: the same at 6 steps",
        ("silent-rl-1/readout.json", "paired_difference_in_share_right", "grpo minus release", "6", "difference"),
        -0.01,
        2,
    ),
    Number(
        7,
        "adapter less the release at reasoning effort 0.02, score",
        (
            "effort-screen-2/readout.json",
            "paired_difference_in_credit",
            "e-grpo-1 at minimal minus release at 0.02",
            "difference",
        ),
        0.1727,
        4,
    ),
    Number(
        7, "BF16 merge, first sample: share of changed entries rounded away", (*ROUNDING, "zero_fraction"), 0.77, 2
    ),
    Number(7, "BF16 merge, first sample: cosine with the intended update", (*ROUNDING, "cosine"), 0.72, 2),
    Number(
        7,
        "BF16 merge, second sample: share of changed entries rounded away",
        (*ROUNDING_CHECK, "all", "zero_fraction"),
        0.76,
        2,
    ),
    Number(
        7, "BF16 merge, second sample: cosine with the intended update", (*ROUNDING_CHECK, "all", "cosine"), 0.71, 2
    ),
    Number(
        7,
        "FP32 merge, second sample: changed entries rounded away",
        (*ROUNDING_CHECK, "fp32_control", "rounded_to_zero"),
        105,
    ),
    Number(7, "training and validation questions the arithmetic audit read", (*NOVEL, "reference_prompts"), 300),
    Number(7, "distinct sequences of arithmetic among them", (*NOVEL, "unique_reference_paths"), 141),
    Number(
        7,
        "held-out questions with a sequence none of them has",
        (*NOVEL, "heldout_vs_release", "absent", "eligible_prompts"),
        25,
    ),
    Number(7, "of those, answered by both models", (*NOVEL, "heldout_vs_release", "absent", "matched"), 23),
    Number(7, "release, right of those 23", (*NOVEL, "heldout_vs_release", "absent", "comparison", "right"), 22),
    Number(7, "adapter, right of those 23", (*NOVEL, "heldout_vs_release", "absent", "grpo", "right"), 23),
    Number(
        7,
        "release, mean generated tokens on those 23",
        (*NOVEL, "heldout_vs_release", "absent", "comparison", "mean_tokens"),
        409,
    ),
    Number(
        7,
        "adapter, mean generated tokens on those 23",
        (*NOVEL, "heldout_vs_release", "absent", "grpo", "mean_tokens"),
        236,
    ),
    Number(
        7,
        "questions both have right on which the adapter is shorter",
        (*NOVEL, "heldout_vs_release", "absent", "joint_shorter"),
        22,
    ),
    Number(
        7,
        "reward comparison: replies whose text could be compared",
        ("rank-direction-1/text.json", "counts", "included"),
        56,
    ),
    Number(
        7,
        "of those, replies whose text after the step numbers is shorter",
        ("rank-direction-1/text.json", "counts", "body_shorter"),
        56,
    ),
    Number(
        7, "generated tokens saved over those pairs", ("rank-direction-1/text.json", "counts", "paired_saving"), 8562
    ),
    Number(
        7,
        "of which in the text after the step numbers",
        ("rank-direction-1/text.json", "counts", "body_saving"),
        6579,
    ),
    Number(8, "release, direct answers right on chains of 1 step", (*LADDER, "1", "right"), 0.99, 2),
    Number(8, "release, direct answers right on chains of 2 steps", (*LADDER, "2", "right"), 0.62, 2),
    Number(8, "release, direct answers right on chains of 4 steps", (*LADDER, "4", "right"), 0.12, 2),
    Number(8, "release, direct answers right on chains of 6 steps", (*LADDER, "6", "right"), 0.05, 2),
    Number(8, "training questions", ("pool-st-1/manifest.json", "rows_built", "grpo", "training_groups"), 282),
    Number(8, "training replies", ("pool-st-1/manifest.json", "rows_built", "grpo", "training_completions"), 2256),
    Number(8, "optimizer steps", ("e-grpo-1/manifest.json", "observed", "optimizer_steps"), 71),
    Number(
        8,
        "seconds of the training job with the model load",
        ("e-grpo-1/manifest.json", "observed", "seconds_whole_job_with_model_load"),
        1965,
    ),
    Number(
        8,
        "seconds of the training command from a clean checkout",
        ("mit-rehearse-1/readout.json", "training_command_seconds"),
        1599,
    ),
    Number(
        8, "the retrained weights are the submitted ones", ("mit-rehearse-1/readout.json", "identical_weights"), True
    ),
    Number(9, "release, right of 36", (*STABLE, "arms", "release", "correct"), 36),
    Number(9, "seed 0, the submitted adapter, right of 36", (*STABLE, "arms", "seed0", "correct"), 36),
    Number(9, "seed 2, right of 36", (*STABLE, "arms", "seed2", "correct"), 36),
    Number(9, "seed 3, trained for this check, right of 36", (*STABLE, "arms", "seed3", "correct"), 36),
    Number(9, "release, mean generated tokens", (*STABLE, "arms", "release", "mean_tokens"), 387.61, 2),
    Number(9, "seed 0, mean generated tokens", (*STABLE, "arms", "seed0", "mean_tokens"), 238.58, 2),
    Number(9, "seed 2, mean generated tokens", (*STABLE, "arms", "seed2", "mean_tokens"), 234.75, 2),
    Number(9, "seed 3, mean generated tokens", (*STABLE, "arms", "seed3", "mean_tokens"), 233.83, 2),
    Number(9, "seed 0 less the release, score", (*STABLE, "vs_release", "seed0", "credit_change"), 0.194, 3),
    Number(
        9,
        "seed 0 less the release, score, interval low",
        (*STABLE, "vs_release", "seed0", "credit_interval", 0),
        0.169,
        3,
    ),
    Number(
        9,
        "seed 0 less the release, score, interval high",
        (*STABLE, "vs_release", "seed0", "credit_interval", 1),
        0.222,
        3,
    ),
    Number(
        9,
        "the 60 development questions at sampling seed 0: adapter less the release, score",
        ("paired-dev-1/audit.json", "by_seed", "0", "paired", "difference"),
        0.193,
        3,
    ),
    Number(
        9,
        "the 60 development questions at sampling seed 0: interval low",
        ("paired-dev-1/audit.json", "by_seed", "0", "paired", "interval", 0),
        0.151,
        3,
    ),
    Number(
        9,
        "the 60 development questions at sampling seed 0: interval high",
        ("paired-dev-1/audit.json", "by_seed", "0", "paired", "interval", 1),
        0.237,
        3,
    ),
    Number(9, "seed 2 less the release, score", (*STABLE, "vs_release", "seed2", "credit_change"), 0.199, 3),
    Number(9, "seed 3 less the release, score", (*STABLE, "vs_release", "seed3", "credit_change"), 0.2, 3),
    Number(
        9,
        "smallest share of tokens a seed saved on one set",
        (*STABLE, "descriptive_sets", "ss1-dev-bins-0003", "fraction_saved", "seed0"),
        0.31,
        2,
    ),
    Number(
        9,
        "largest share of tokens a seed saved on one set",
        (*STABLE, "descriptive_sets", "ss1-dev-bins-0004", "fraction_saved", "seed2"),
        0.47,
        2,
    ),
    Number(9, "the rule fixed before collection is met", (*STABLE, "consistent_on_sample"), True),
    Number(10, "requests", (*TWO, "requests"), 80),
    Number(10, "one starting count: adapter, right of 40", (*TWO, "one_source", "adapter", "replies_right"), 40),
    Number(10, "one starting count: release, right of 40", (*TWO, "one_source", "release", "replies_right"), 38),
    Number(10, "two starting counts: adapter, right of 40", (*TWO, "two_sources", "adapter", "replies_right"), 40),
    Number(10, "two starting counts: release, right of 40", (*TWO, "two_sources", "release", "replies_right"), 39),
    Number(10, "one starting count: release, cut off", (*TWO, "one_source", "release", "cut_off"), 2),
    Number(10, "two starting counts: release, cut off", (*TWO, "two_sources", "release", "cut_off"), 1),
    Number(10, "one starting count: adapter, cut off", (*TWO, "one_source", "adapter", "cut_off"), 0),
    Number(10, "two starting counts: adapter, cut off", (*TWO, "two_sources", "adapter", "cut_off"), 0),
    Number(
        10,
        "one starting count: adapter, mean generated tokens",
        (*TWO, "one_source", "adapter", "mean_generated_tokens"),
        287,
    ),
    Number(
        10,
        "one starting count: release, mean generated tokens",
        (*TWO, "one_source", "release", "mean_generated_tokens"),
        501,
    ),
    Number(
        10,
        "two starting counts: adapter, mean generated tokens",
        (*TWO, "two_sources", "adapter", "mean_generated_tokens"),
        282,
    ),
    Number(
        10,
        "two starting counts: release, mean generated tokens",
        (*TWO, "two_sources", "release", "mean_generated_tokens"),
        485,
    ),
    Number(
        10,
        "one starting count: queries the adapter solved of 10",
        (*TWO, "one_source", "adapter", "queries_solved"),
        10,
    ),
    Number(
        10,
        "one starting count: queries the release solved of 10",
        (*TWO, "one_source", "release", "queries_solved"),
        8,
    ),
    Number(
        10,
        "two starting counts: queries the adapter solved of 10",
        (*TWO, "two_sources", "adapter", "queries_solved"),
        10,
    ),
    Number(
        10,
        "two starting counts: queries the release solved of 10",
        (*TWO, "two_sources", "release", "queries_solved"),
        9,
    ),
    Number(
        10,
        "one starting count: share of tokens saved where both are right",
        (*TWO, "one_source", "token_saving_both_right"),
        0.41,
        2,
    ),
    Number(
        10,
        "two starting counts: share of tokens saved where both are right",
        (*TWO, "two_sources", "token_saving_both_right"),
        0.41,
        2,
    ),
    Number(10, "the registered contrast", (*TWO, "contrast"), -1),
    Number(11, "prompts", (*IFEVAL, "prompts"), 80),
    Number(11, "release, prompts with every instruction met", (*IFEVAL, "first", "met"), 68),
    Number(11, "adapter, prompts with every instruction met", (*IFEVAL, "second", "met"), 69),
    Number(
        11, "difference in the share met, adapter less release", (*IFEVAL, "met_difference", "difference"), 0.0125, 4
    ),
    Number(11, "its interval, low", (*IFEVAL, "met_difference", "interval", 0), -0.05, 3),
    Number(11, "its interval, high", (*IFEVAL, "met_difference", "interval", 1), 0.075, 3),
    Number(11, "release, replies cut off", (*IFEVAL, "first", "by_status", "cut_off"), 7),
    Number(11, "adapter, replies cut off", (*IFEVAL, "second", "by_status", "cut_off"), 2),
    Number(11, "release, missed after a normal stop", (*IFEVAL, "first", "by_status", "missed"), 5),
    Number(11, "adapter, missed after a normal stop", (*IFEVAL, "second", "by_status", "missed"), 9),
    Number(11, "single instructions asked", (*IFEVAL, "first", "instructions_asked"), 121),
    Number(11, "release, single instructions followed", (*IFEVAL, "first", "instructions_followed"), 104),
    Number(11, "adapter, single instructions followed", (*IFEVAL, "second", "instructions_followed"), 107),
    Number(11, "instructions on length", (*IFEVAL, "first", "by_family", "length_constraints", "asked"), 21),
    Number(
        11,
        "release, instructions on length followed",
        (*IFEVAL, "first", "by_family", "length_constraints", "followed"),
        17,
    ),
    Number(
        11,
        "adapter, instructions on length followed",
        (*IFEVAL, "second", "by_family", "length_constraints", "followed"),
        16,
    ),
    Number(11, "release, mean generated tokens", (*IFEVAL, "first", "mean_generated_tokens"), 753),
    Number(11, "adapter, mean generated tokens", (*IFEVAL, "second", "mean_generated_tokens"), 582),
    Number(12, "release, first right of 36", (*SWITCH, "first", "release", "right"), 36),
    Number(12, "adapter, first right of 36", (*SWITCH, "first", "grpo", "right"), 35),
    Number(12, "release, later right of 36", (*SWITCH, "later", "release", "right"), 36),
    Number(12, "adapter, later right of 36", (*SWITCH, "later", "grpo", "right"), 36),
    Number(12, "release, pairs solved of 36", (*SWITCH, "solved_pairs", "release"), 36),
    Number(12, "adapter, pairs solved of 36", (*SWITCH, "solved_pairs", "grpo"), 35),
    Number(12, "release, all four right of 18", (*SWITCH, "all_four", "release"), 18),
    Number(12, "adapter, all four right of 18", (*SWITCH, "all_four", "grpo"), 17),
    Number(12, "release, later tokens", (*SWITCH, "later", "release", "tokens"), 13330),
    Number(12, "adapter, later tokens", (*SWITCH, "later", "grpo", "tokens"), 7900),
    Number(12, "combined rule met", (*SWITCH, "supports_sample_criterion"), False),
    Number(12, "fjord after step 9", (*EXAMPLE, "state", "9", "fjord"), 25),
    Number(12, "krill after step 9", (*EXAMPLE, "state", "9", "krill"), 8),
    Number(12, "fjord after step 10", (*EXAMPLE, "state", "10", "fjord"), 8),
    Number(12, "krill after step 10", (*EXAMPLE, "state", "10", "krill"), 25),
    Number(12, "fjord after step 11", (*EXAMPLE, "state", "11", "fjord"), 16),
    Number(12, "krill after step 11", (*EXAMPLE, "state", "11", "krill"), 25),
    Number(12, "fjord after step 12", (*EXAMPLE, "state", "12", "fjord"), 16),
    Number(12, "krill after step 12", (*EXAMPLE, "state", "12", "krill"), 20),
    Number(12, "fjord first, adapter answer", (*EXAMPLE, "replies", "first", "grpo"), 20),
    Number(12, "fjord third, adapter answer", (*EXAMPLE, "replies", "third", "grpo"), 16),
    Number(12, "fjord first, release answer", (*EXAMPLE, "replies", "first", "release"), 16),
    Number(12, "fjord third, release answer", (*EXAMPLE, "replies", "third", "release"), 16),
)
SAVINGS = (
    Saving(
        1,
        "fewer generated tokens, adapter against release",
        (*DEV, "adapter", "mean_generated_tokens"),
        (*DEV, "release", "mean_generated_tokens"),
        41,
    ),
    Saving(
        1,
        "fewer seconds a reply, adapter against release",
        (*DEV, "adapter", "mean_seconds"),
        (*DEV, "release", "mean_seconds"),
        32,
    ),
    Saving(4, "Reasoning Gym: fewer generated tokens", (*GYM, "adapter_tokens"), (*GYM, "release_tokens"), 25),
    Saving(
        4,
        "CRUXEval-O: fewer generated tokens",
        (*CRUX, "arms", "grpo", "generated_tokens"),
        (*CRUX, "arms", "release", "generated_tokens"),
        26,
    ),
    Saving(
        4,
        "Math: fewer generated tokens",
        (*MATH, "e-grpo-1", "all", "mean_generated_tokens"),
        (*MATH, "release", "all", "mean_generated_tokens"),
        19,
    ),
    Saving(
        5,
        "fewer generated tokens, short-first against permuted",
        (*REWARD, "ordinary_tokens"),
        (*REWARD, "permuted_tokens"),
        31,
    ),
    Saving(
        7,
        "24-step lists: fewer generated tokens",
        (*LENGTH, "adapter", "mean_tokens"),
        (*LENGTH, "release", "mean_tokens"),
        47,
    ),
    Saving(
        7,
        "held-out questions with new arithmetic: fewer generated tokens",
        (*NOVEL, "heldout_vs_release", "absent", "grpo", "mean_tokens"),
        (*NOVEL, "heldout_vs_release", "absent", "comparison", "mean_tokens"),
        42,
    ),
    Saving(
        9,
        "seed 0: fewer generated tokens",
        (*STABLE, "arms", "seed0", "tokens"),
        (*STABLE, "arms", "release", "tokens"),
        38,
    ),
    Saving(
        9,
        "seed 2: fewer generated tokens",
        (*STABLE, "arms", "seed2", "tokens"),
        (*STABLE, "arms", "release", "tokens"),
        39,
    ),
    Saving(
        9,
        "seed 3: fewer generated tokens",
        (*STABLE, "arms", "seed3", "tokens"),
        (*STABLE, "arms", "release", "tokens"),
        40,
    ),
    Saving(
        12,
        "fewer tokens on later targets both solved",
        (*SWITCH, "later_joint_success", "grpo", "tokens"),
        (*SWITCH, "later_joint_success", "release", "tokens"),
        40.7,
        1,
    ),
)


@cache
def _file(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def stored(source: tuple):
    """The value at ``source``: a file under results/, then the keys and list indices down to the value."""
    value = _file(source[0])
    for key in source[1:]:
        value = value[key]
    return value


def mismatches() -> list[str]:
    """One line for every number or saving that is not what its file holds after rounding."""
    wrong = []
    for number in NUMBERS:
        value = stored(number.source)
        found = value if isinstance(value, bool) else round(value, number.digits)
        if found != number.shown or isinstance(found, bool) != isinstance(number.shown, bool):
            wrong.append(f"claim {number.claim}, {number.label}: shown {number.shown}, stored {value}")
    for saving in SAVINGS:
        raw = 100 * (1 - stored(saving.less) / stored(saving.more))
        percent = round(raw, saving.digits) if saving.digits else round(raw)
        if percent != saving.percent:
            wrong.append(f"claim {saving.claim}, {saving.label}: shown {saving.percent}%, stored {percent}%")
    return wrong


def _where(source: tuple) -> str:
    return f"`{source[0]}` → `{'.'.join(str(key) for key in source[1:])}`"


def sheet() -> str:
    """The sheet as markdown: per claim, each number as shown and the file and field it is read from."""
    lines = [
        "# Numbers for the writeup",
        "",
        "Written by `python -m competition.state_tracking.writeup_numbers`, which first checks every value against",
        "its file under `competition/state_tracking/results/`. Do not edit by hand. A number is shown rounded; the",
        "file holds the full value.",
    ]
    for index, claim in enumerate(CLAIMS, 1):
        lines += ["", f"## {claim}", "", "| Number | Shown | Read from |", "|---|---:|---|"]
        for number in NUMBERS:
            if number.claim == index:
                shown = (
                    {True: "yes", False: "no"}.get(number.shown, number.shown)
                    if isinstance(number.shown, bool)
                    else number.shown
                )
                lines.append(f"| {number.label} | {shown} | {_where(number.source)} |")
        for saving in SAVINGS:
            if saving.claim == index:
                lines.append(
                    f"| {saving.label} | {saving.percent}% | one less {_where(saving.less)} over {_where(saving.more)} |"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    wrong = mismatches()
    if wrong:
        sys.exit("\n".join(["Numbers that differ from their files:", *wrong]))
    SHEET.write_text(sheet())
    sys.stdout.write(f"{len(NUMBERS)} numbers and {len(SAVINGS)} savings match their files -> {SHEET.name}\n")


if __name__ == "__main__":
    main()
