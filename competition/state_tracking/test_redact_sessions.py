"""The session redactor: what it replaces, that it leaves nothing it looks for, and that it prints no value."""

import json

import pytest

from . import redact_sessions as tool

HF = "hf_" + "a1B2" * 9
WC = "wc-" + "0123456789abcdef" * 2
ROUTER = "sk-or-v1-" + "ab12" * 16
SECRETS = {
    "Hugging Face token": HF,
    "White Circle key": WC,
    "OpenRouter key": ROUTER,
    "API key": "sk-" + "Zy9" * 12,
    "GitHub token": "ghp_" + "Q7" * 18,
    "AWS key id": "AKIA" + "ABCD1234" * 2,
    "Modal token": "ak-" + "m0dal" * 5,
    "event join link": "luma.com/join/g-4AbCdEfGh",
    "email address": "first.last+tag@mail.example.org",
    "private key": "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\ndef\n-----END OPENSSH PRIVATE KEY-----",
}


def test_every_kind_of_secret_is_replaced_by_its_name():
    assert set(SECRETS) == {name for name, _ in tool.PATTERNS}
    for name, value in SECRETS.items():
        clean, counts = tool.redact(f"before {value} after")
        assert clean == f"before [redacted {name}] after" and counts == {name: 1}, name
    text = json.dumps({"content": f"export HF_TOKEN={HF}", "user": "Mail me at a@b.co or a@b.co", "key": WC})
    clean, counts = tool.redact(text)
    assert counts == {"Hugging Face token": 1, "email address": 2, "White Circle key": 1}
    assert (
        all(value not in clean for value in (HF, WC, "a@b.co"))
        and json.loads(clean)["key"] == "[redacted White Circle key]"
    )


def test_ordinary_text_and_code_are_left_alone():
    kept = "uses: actions/checkout@v4, wc-omit-2, sk-learn, hf_hub_download(repo), commit 452cac0555a3068d, ak-47"
    assert tool.redact(kept) == (kept, {})


def test_a_copy_holds_none_of_what_it_looks_for_and_the_report_prints_no_value(tmp_path, capsys, monkeypatch):
    source = tmp_path / "sessions"
    (source / "sub").mkdir(parents=True)
    (source / "main.jsonl").write_text(
        "\n".join(json.dumps({"n": i, "text": v}) for i, v in enumerate(SECRETS.values()))
    )
    (source / "sub" / "agent.jsonl").write_text(json.dumps({"text": "nothing secret here"}) + "\n")
    out = tmp_path / "copy"
    monkeypatch.setattr("sys.argv", ["redact_sessions", "--source", str(source), "--out", str(out)])
    tool.main()
    printed = capsys.readouterr().out
    assert "2 files copied" in printed and all(value not in printed for value in SECRETS.values())
    assert (
        tool.residue(out) == {}
        and (out / "sub" / "agent.jsonl").read_text() == (source / "sub" / "agent.jsonl").read_text()
    )
    assert sum(tool.residue(source).values()) == len(SECRETS)
    with pytest.raises(FileExistsError):
        tool.copy_redacted(source, out)
    (source / "blob.bin").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="not UTF-8"):
        tool.copy_redacted(source, tmp_path / "other")
