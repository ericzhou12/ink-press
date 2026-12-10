"""The cold rerun of the manifest's run.command, in the parts that need neither Modal nor a GPU: the command,
the check that the clone it runs from is one commit and nothing else, the environment a participant's Halo
shell gives a command, and the line that tells where the wrapper writes.
"""

import re
import shutil
import subprocess
from pathlib import Path

LABEL = re.compile(r"cold-(run|smoke|preflight)-[1-9]\d*")
OUTPUT_LINE = re.compile(r"(?:full|smoke) output in (/\S+)")
SCRATCH_VARIABLES = ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR", "HALO_DATA_ROOT")


def command(adapter: str, adapter_commit: str, *, smoke: bool) -> list[str]:
    """The run.command of the manifest, word for word, with ``--smoke`` added for the six-question rehearsal."""
    words = ["python", "-m", "competition.state_tracking.reproduce", adapter, adapter_commit]
    return [*words, "--smoke"] if smoke else words


def require_clean_checkout(checkout: Path) -> str:
    """The full commit a clone is at. Raises ValueError when the clone holds a modified, untracked or ignored
    file, so that what runs is that commit and nothing a working directory collected."""
    status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--ignored"], text=True)
    if status.strip():
        raise ValueError(f"{checkout} is not a fresh clone: git status lists {len(status.splitlines())} paths")
    return subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()


def build_environment(inherited: dict[str, str], scratch: Path) -> dict[str, str]:
    """The environment of the command: the image's own, with the caches and scratch a Halo shell points at one
    empty volume, and without the PYTHONPATH the launcher needs for its own import."""
    kept = {name: value for name, value in inherited.items() if name != "PYTHONPATH"}
    values = (scratch / "hf", scratch / "hf" / "datasets", scratch / "tmp", scratch)
    return kept | dict(zip(SCRATCH_VARIABLES, map(str, values), strict=True))


def find_output_root(line: str) -> Path | None:
    """The directory the wrapper says it writes to, or None when ``line`` is not that announcement."""
    found = OUTPUT_LINE.fullmatch(line.strip())
    return Path(found[1]) if found else None


def save_output(root: Path, out: Path) -> Path:
    """Copy all the wrapper wrote into ``out`` and return the copy. Nothing is left out: the audit of a full
    run checks the downloaded adapter files beside the replies."""
    return Path(shutil.copytree(root, out / "output"))
