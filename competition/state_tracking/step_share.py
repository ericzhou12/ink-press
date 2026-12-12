"""How much of a reply is its numbered steps: over the saved development replies of the release and of the
adapter, the share of the characters a model wrote that sit on the lines of its twelve steps.

Run: python -m competition.state_tracking.step_share
"""

import json
import re
import sys
from pathlib import Path

from .generator import LENGTH
from .readout import load

RUN = Path(__file__).parent / "results" / "paired-dev-1"
# A step's line opens on its number, with or without the word "Step" before it.
LABEL = re.compile(r"\s*(?:[Ss]tep\s*)?(\d{1,2})(?!\d)")


def step_lines(reasoning: str) -> tuple[int, set[int]]:
    """The characters of ``reasoning`` on lines that open on a step number from 1 to LENGTH, with line ends left
    out, and the step numbers found."""
    characters, found = 0, set()
    for line in reasoning.split("\n"):
        label = LABEL.match(line)
        if label and 1 <= int(label[1]) <= LENGTH:
            characters += len(line)
            found.add(int(label[1]))
    return characters, found


def shares(replies: list[dict]) -> dict:
    """Over ``replies``: how many number every step, the characters written (reasoning and answer), those on step
    lines and those of the answer, and the two as shares of all characters."""
    written = on_steps = answers = numbered = 0
    for reply in replies:
        reasoning, answer = reply["reasoning"] or "", reply["response"] or ""
        characters, found = step_lines(reasoning)
        written += len(reasoning) + len(answer)
        on_steps += characters
        answers += len(answer)
        numbered += len(found) == LENGTH
    return {
        "replies": len(replies),
        "replies_that_number_every_step": numbered,
        "characters": written,
        "characters_on_step_lines": on_steps,
        "characters_of_the_answer": answers,
        "share_on_step_lines": round(on_steps / written, 4),
        "share_of_the_answer": round(answers / written, 4),
    }


def main() -> None:
    found = {arm: shares(load(str(RUN / arm / "replies.jsonl"))) for arm in ("release", "adapter")}
    sys.stdout.write(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
