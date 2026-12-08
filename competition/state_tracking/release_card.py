"""Fill the article address in a local Halo model or dataset card. No network access."""

from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

PLACEHOLDER = "WRITEUP_ADDRESS"


def _has_access_parameter(part: str) -> bool:
    """Catch common signed links and preview credentials, including parameters in a fragment route."""
    for name, _ in parse_qsl(part.replace("?", "&")):
        key = name.casefold().replace("-", "_")
        if key in {"__sign", "jwt", "key", "token", "signature", "sig", "api_key", "apikey", "password", "auth"}:
            return True
        if key.endswith(("_token", "_signature", "_api_key")):
            return True
    return False


def render_card(path: Path, writeup: str | None) -> str:
    """Leave the marker for a local draft, or substitute one HTTPS address for a release."""
    card = path.read_text(encoding="utf-8")
    if card.count(PLACEHOLDER) != 1:
        raise ValueError(f"{path.name} should name {PLACEHOLDER} once")
    if writeup is None:
        return card
    url = urlsplit(writeup)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or PLACEHOLDER in writeup
        or any(c.isspace() or not c.isprintable() for c in writeup)
    ):
        raise ValueError("Supply a single public HTTPS writeup address")
    if _has_access_parameter(url.query) or _has_access_parameter(url.fragment):
        raise ValueError("Use the public HTTPS article address without access tokens or signatures")
    return card.replace(PLACEHOLDER, writeup)
