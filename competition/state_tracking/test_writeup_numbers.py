"""The numbers sheet: every number is what its result file holds, and the committed sheet is the generated one."""

from . import writeup_numbers as sheet


def test_every_number_and_saving_is_what_its_file_holds():
    assert sheet.mismatches() == []
    assert {number.claim for number in sheet.NUMBERS} == set(range(1, len(sheet.CLAIMS) + 1))
    assert len({(number.claim, number.label) for number in sheet.NUMBERS}) == len(sheet.NUMBERS)


def test_a_wrong_number_a_wrong_saving_and_a_number_for_a_flag_are_caught(monkeypatch):
    first = sheet.NUMBERS[0]
    flag = next(number for number in sheet.NUMBERS if number.shown is True)
    monkeypatch.setattr(sheet, "NUMBERS", (first._replace(shown=first.shown + 1),))
    monkeypatch.setattr(sheet, "SAVINGS", (sheet.SAVINGS[0]._replace(percent=sheet.SAVINGS[0].percent + 1),))
    wrong = sheet.mismatches()
    assert len(wrong) == 2 and "shown 178, stored 177" in wrong[0] and "shown 42%, stored 41%" in wrong[1]
    monkeypatch.setattr(sheet, "NUMBERS", (flag._replace(shown=1),))
    monkeypatch.setattr(sheet, "SAVINGS", ())
    assert len(sheet.mismatches()) == 1, "a stored True is not the number 1"


def test_the_committed_sheet_is_the_generated_one():
    assert sheet.SHEET.read_text() == sheet.sheet()
    assert sheet.sheet().count("\n## ") == len(sheet.CLAIMS)
