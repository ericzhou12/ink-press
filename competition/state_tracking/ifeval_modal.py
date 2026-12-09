"""One detached H200 for the frozen IFEVAL comparison."""

import time
from pathlib import Path

from . import panel_worker as worker
from .panel_modal import configure

PANEL = worker.IFEVAL
app, volume, register = configure(PANEL, "ifeval")


@register
def collect(revision: str) -> None:
    started = time.monotonic()
    volume.reload()
    worker.measure(PANEL, revision, (Path("/workspace") / PANEL.filename).read_bytes(), started, commit=volume.commit)
