"""Tests for the single-run engine (src/engine): reading rules, count reconciliation, workbook output."""

import os
from pathlib import Path

import numpy as np
import openpyxl
import pymupdf
import pytest
from PIL import Image

from src.engine import card_reader as CR
from src.engine import ocr as O
from src.engine.cover import _candidates
from src.engine.excel import verify_written, write_workbook
from src.engine.pages import load_page_gray
from src.engine.reconcile import COLUMNS, reconcile
from src.engine.run import confirm_serials_by_sequence, output_name
from src.field_extractor import FieldExtractor

FIXTURE = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "Booth 23 KAVURUVARIPALLE.pdf"


# ---------------------------------------------------------------------------------------------
# Initials / separators (the code that used to strip "I." / "PI.")
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line,expected", [
    ("Name :|.RAMESH", "|.RAMESH"),           # OCR'd initial I must stay (re-read later), not be swallowed
    ("Name : I.RAMESH", "I.RAMESH"),
    ("Name : PI. SUMATHI", "PI. SUMATHI"),
    ("Name: !.NARESH", "!.NARESH"),
    ("Name :- ANITA SAMPLE", "ANITA SAMPLE"),
])
def test_label_separator_never_swallows_initials(line, expected):
    assert FieldExtractor().parse_text_block(line)["name"] == expected


def test_father_label_keeps_initial():
    r = FieldExtractor().parse_text_block("Name : X\nFathers Name: I.SIDDAPPA NAIDU")
    assert r["relationship_type"].value == "Father"
    assert r["father_name"] == "I.SIDDAPPA NAIDU"


# ---------------------------------------------------------------------------------------------
# Word spacing from measured gaps
# ---------------------------------------------------------------------------------------------

def test_join_words_spacing_rules():
    assert CR.join_words(["SITARA", "E"], [3])[0] == "SITARA E"        # 3 px letter-letter gap is a space
    assert CR.join_words(["E.", "TESTI"], [1])[0] == "E.TESTI"         # dot then no gap
    assert CR.join_words(["I.", "SAMPLERI"], [4])[0] == "I. SAMPLERI"    # dot then a clear gap
    txt, amb = CR.join_words(["PI.", "SUB"], [3])                       # dot then 3 px: ambiguous
    assert txt == "PI. SUB" and amb == [3]


def _glyph_line(spec):
    """Synthetic line: spec = list of ('g', width) glyph blocks, ('s', px) spaces, ('.',) dot."""
    img = np.full((14, 200), 255, np.uint8)
    x = 2
    for item in spec:
        if item[0] == "g":
            img[2:12, x:x + item[1]] = 0
            x += item[1]
        elif item[0] == "s":
            x += item[1]
        elif item[0] == ".":
            img[10:12, x:x + 2] = 0
            x += 2
    return img


def test_split_words_gaps_and_dots():
    # "AB C" : letters 1 px apart, word gap 4 px
    line = _glyph_line([("g", 5), ("s", 1), ("g", 5), ("s", 4), ("g", 5)])
    words = O.split_words(line)
    assert len(words) == 2 and O.word_gaps(words) == [4]
    # a dot is read with the word before it; the gap before the dot is kept ("E.TESTI" 3|1 vs "R .TESTMURTI" 5|1)
    line = _glyph_line([("g", 5), ("s", 3), (".",), ("s", 1), ("g", 5), ("s", 1), ("g", 5)])
    words = O.split_words(line)
    assert len(words) == 2 and O.word_gaps(words) == [1] and O.LAST_PREDOT[0] == 3
    line = _glyph_line([("g", 5), ("s", 5), (".",), ("s", 1), ("g", 5), ("s", 1), ("g", 5)])
    words = O.split_words(line)
    assert O.word_gaps(words) == [1] and O.LAST_PREDOT[0] == 5
    assert CR.join_words(["R", ".", "TESTMURTI"], [5, 1])[0] == "R .TESTMURTI"
    assert CR.join_words(["E.", "TESTI"], [1])[0] == "E.TESTI"


# ---------------------------------------------------------------------------------------------
# Agreement rules
# ---------------------------------------------------------------------------------------------

def test_consensus_requires_both_engines():
    assert CR.consensus("epic", [("tess", "ABC1233550"), ("rapid", "ABC1233550")]) == "ABC1233550"
    # same engine twice is not enough
    assert CR.consensus("age", [("rapid", "65"), ("rapid_gamma", "65")]) is None
    # two values each backed by both engines -> ambiguous
    assert CR.consensus("age", [("tess", "55"), ("rapid", "55"), ("tess_gamma", "65"), ("rapid_gamma", "65")]) is None
    # invalid values never win
    assert CR.consensus("epic", [("tess", "ABC123350"), ("rapid", "ABC123350")]) is None


def test_age_compatible_corroboration():
    assert CR.consensus("age", [("tess", "&5"), ("rapid", "55"), ("rapid_gamma", "55")]) == "55"
    assert CR.consensus("age", [("tess", "63"), ("rapid", "53"), ("rapid_gamma", "53")]) is None


def test_gender_closed_vocabulary():
    assert CR.gender_class("Femaie") == "Female"
    assert CR.gender_class("Fomale") == "Female"
    assert CR.gender_class("Maie") == "Male"
    assert CR.gender_class("Mel") == ""
    assert CR.consensus("gender", [("tess", "Femaie"), ("rapid", "Female")]) == "Female"


def test_stroke_letters_and_case():
    assert CR.merge_letters("DILL!", "DILLI") == "DILLI"
    m = CR.merge_letters("Pl.SAMPLEENA", "PI.SAMPLEENA")
    assert CR._settle_stroke_case(m) == "PI.SAMPLEENA"
    assert CR._settle_stroke_case(CR.merge_letters("Dilli", "DiIli")) is None  # mixed case: no decision
    assert CR.merge_letters("1.", "|.") is None  # no read produced a letter


def _name_cell(reads, img_reads=()):
    cell = CR.CardCell("name")
    for m, v in reads:
        cell.add(m, v)
    cell.img_reads.extend(img_reads)
    return cell


def test_name_consensus_uses_image_spacing_and_other_engine_letters():
    cell = _name_cell([("tess", "SITARAE"), ("rapid_words", "SITARA E")], [("rapid", "SITARA E", [])])
    assert cell.settle() and cell.value == "SITARA E"
    cell = _name_cell([("tess", "Pl. SAMPLEENA"), ("rapid_words", "PI. SAMPLEENA")], [("rapid", "PI. SAMPLEENA", [])])
    assert cell.settle() and cell.value == "PI. SAMPLEENA"
    # two Tesseract reads agreeing on a dropped space is not accepted
    cell = _name_cell([("tess", "ANITASAMPLE"), ("tess_words", "ANITASAMPLE")])
    assert not cell.settle()


def test_single_read_only_when_clean():
    cell = _name_cell([("tess", "RAVI KUMAR")])
    cell.single_ok = True
    assert cell.settle() and cell.how == "single clean read"
    cell = _name_cell([("tess", "RAVI KUMAR")])
    cell.single_ok, cell.forced = True, True  # deleted / stamped card: needs two reads
    assert not cell.settle()


# ---------------------------------------------------------------------------------------------
# Counts, statuses, sequence corroboration
# ---------------------------------------------------------------------------------------------

def _card(serial, status="Active", gender="Male", epic=None, unresolved=None, resolved=True):
    cells = {k: {"value": "", "resolved": True, "reason": "", "reads": []} for k in ("epic", "name", "rel", "house", "age", "gender")}
    cells["serial"] = {"value": str(serial), "resolved": resolved, "reason": "", "reads": []}
    return {
        "page": 3, "card_index": serial, "values": {
            "Serial No": str(serial), "Voter ID": epic or f"ABC{serial:07d}", "Name": "X", "Father Name": "Y",
            "House No": "1-1", "Age": "30", "Gender": gender, "Other Relation": "", "Status": status},
        "cells": cells, "unresolved": dict(unresolved or {}), "relation_type": "Father",
        "badge_reads": [], "stamp_score": 0, "unreadable": False,
    }


COVER = {"found": True, "start_serial": 1, "end_serial": 6, "male": 2, "female": 2, "third": 0, "net_total": 4}


def test_reconcile_verified_only_when_every_check_passes():
    cards = [_card(1), _card(2, gender="Female"), _card(3, "Deleted"), _card(4), _card(5, gender="Female"), _card(6, "Deleted", "Male")]
    rec = reconcile(cards, COVER, None)
    assert rec["counts"]["rows"] == 6 and rec["counts"]["active"] == 4 and rec["counts"]["deleted"] == 2
    assert rec["verdict"] == "VERIFIED"
    # one unresolved cell -> NOT VERIFIED, statuses untouched
    cards[0]["unresolved"] = {"Name": "Reads disagree"}
    rec = reconcile(cards, COVER, None)
    assert rec["verdict"] == "NOT VERIFIED"
    assert [c["values"]["Status"] for c in cards].count("Deleted") == 2


def test_reconcile_missing_and_repeated_serials_and_active_only_duplicates():
    cards = [_card(1), _card(2, gender="Female"), _card(2, gender="Female"), _card(4), _card(5, "Deleted", epic="ABC0000001")]
    rec = reconcile(cards, COVER, None)
    assert rec["missing_serials"] == [3, 6]
    assert rec["repeated_serials"] == [2]
    # a Deleted row may repeat an Active Voter ID; only Active duplicates count
    assert "ABC0000001" not in rec["dup_epics"]
    assert rec["verdict"] == "NOT VERIFIED"


def test_reconcile_without_cover_is_never_verified():
    rec = reconcile([_card(1)], {"found": False, "note": "not read"}, None)
    assert rec["verdict"] == "NOT VERIFIED"


def test_sequence_confirms_only_a_real_read():
    cards = [_card(10), _card(11, resolved=False), _card(12)]
    cards[1]["cells"]["serial"]["reads"] = [["tess", "44"], ["rapid", "11"], ["rapid_gamma", "11"]]
    cards[1]["unresolved"] = {"Serial No": "Reads disagree"}
    assert confirm_serials_by_sequence(cards) == 1
    assert cards[1]["values"]["Serial No"] == "11" and not cards[1]["unresolved"]
    # RapidOCR read something else: the sequence never supplies the value
    cards = [_card(10), _card(11, resolved=False), _card(12)]
    cards[1]["values"]["Serial No"] = "44"
    cards[1]["cells"]["serial"]["reads"] = [["tess", "44"], ["rapid", "41"], ["rapid_gamma", "41"]]
    assert confirm_serials_by_sequence(cards) == 0
    assert cards[1]["values"]["Serial No"] == "44"


def test_cover_candidates_need_table_arithmetic():
    assert (1, 786, 375, 375, 0, 750) in _candidates("Serial No. Male Female\n1 786 375 375 0 750\n")
    assert _candidates("1 786 375 375 0 751") == []


# ---------------------------------------------------------------------------------------------
# Workbook
# ---------------------------------------------------------------------------------------------

def test_workbook_nine_columns_deleted_rows_red_and_check_sheet(tmp_path):
    cards = [_card(1), _card(2, gender="Female"), _card(3, "Deleted"), _card(4), _card(5, gender="Female"), _card(6, "Deleted")]
    cards[1]["unresolved"] = {"Father Name": "Father Name blank on a Father card"}
    cards[1]["values"]["Father Name"] = ""
    cards[5]["unreadable"] = True
    cards[3]["values"]["Father Name"] = ""
    cards[3]["values"]["Other Relation"] = "Husband: Z"
    cards[3]["relation_type"] = "Husband"
    rec = reconcile(cards, COVER, None)
    meta = {"pdf_name": "x.pdf"}
    path = tmp_path / output_name(Path("Booth 9 X.pdf"))
    assert path.name == "Booth 9 X_voters.xlsx"
    write_workbook(path, cards, rec, COVER, None, {}, meta)
    rec["_reopen_row"] = meta["reopen_check_row"]
    assert verify_written(path, cards, rec)["ok"]

    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Voters", "Check"]
    ws = wb["Voters"]
    assert [c.value for c in ws[1]] == COLUMNS == [
        "Serial No", "Voter ID", "Name", "Father Name", "House No", "Age", "Gender", "Other Relation", "Status"]
    assert ws.max_row - 1 == 6                                   # every printed serial, deleted included
    assert [ws.cell(r, 9).value for r in range(2, 8)].count("Deleted") == 2
    assert ws.cell(3, 4).fill.start_color.rgb.endswith("FFFF00")   # blank Father Name on a Father card
    assert all(ws.cell(7, c).fill.start_color.rgb.endswith("F4A6A6") for c in range(1, 10))  # unreadable Deleted row: red
    assert all(ws.cell(4, c).fill.start_color.rgb.endswith("FDE2E2") for c in range(1, 10))  # Deleted row: light red
    assert ws.cell(2, 1).fill.fill_type is None                                             # Active row untouched
    assert ws.cell(5, 4).value in (None, "") and ws.cell(5, 8).value == "Husband: Z"
    assert ws.cell(2, 2).number_format == "@" and ws.cell(2, 5).number_format == "@"
    ck = wb["Check"]
    assert ck["B1"].value == "NOT VERIFIED"
    assert any(str(c.value).startswith("Deleted rows: cells not confirmed") for row in ck.iter_rows() for c in row)


def test_deleted_row_doubtful_cells_are_red_not_yellow():
    """A doubtful Name / House No on a Deleted row is not yellow; Serial No and Status still are."""
    from src.engine.card_reader import derive_row

    card = _card(3, "Deleted")
    card["cells"] = {k: {"value": v, "resolved": True, "reason": "", "how": "", "reads": []}
                     for k, v in (("serial", "3"), ("epic", "ABC0000003"), ("name", "TEST NAME"), ("rel", "TEST FATHER"),
                                  ("house", "1-1"), ("age", "30"), ("gender", "Male"))}
    card["relation_type"] = "Father"
    for k in ("name", "house", "serial"):
        card["cells"][k].update(resolved=False, reason="Reads disagree")
    derive_row(card)
    assert set(card["unresolved"]) == {"Serial No"}
    assert set(card["deleted_unread"]) == {"Name", "House No"}
    card["values"]["Status"] = "Active"                       # the same cells on an Active row stay yellow
    derive_row(card)
    assert set(card["unresolved"]) == {"Serial No", "Name", "House No"} and card["deleted_unread"] == {}


# ---------------------------------------------------------------------------------------------
# Native page access
# ---------------------------------------------------------------------------------------------

def test_load_page_gray_uses_embedded_scan_at_native_size(tmp_path):
    img = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (1400, 4))[:, :1000])
    png = tmp_path / "scan.png"
    img.save(png)
    pdf = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=700)
    page.insert_image(page.rect, filename=str(png))
    doc.save(str(pdf))
    with pymupdf.open(str(pdf)) as d:
        gray, meta = load_page_gray(d, 0)
    assert meta["source"] == "embedded"
    assert gray.shape == (1400, 1000)


# ---------------------------------------------------------------------------------------------
# Booth 23 end to end (slow; opt-in): counts must come from the first page, never hardcoded
# ---------------------------------------------------------------------------------------------

@pytest.mark.skipif(not (FIXTURE.exists() and os.getenv("RUN_BOOTH23") == "1"), reason="set RUN_BOOTH23=1 (needs the local fixture)")
def test_booth23_end_to_end(tmp_path):
    from src.engine.run import run_single_pdf

    res = run_single_pdf(FIXTURE, tmp_path, save_crops=False)
    cover = res["cover"]
    assert cover and cover["found"]
    assert res["rows"] == cover["end_serial"] - cover["start_serial"] + 1
    assert res["active"] == cover["net_total"]
    assert (res["active_male"], res["active_female"], res["active_third"]) == (cover["male"], cover["female"], cover["third"])
    assert res["missing_serials"] == [] and res["repeated_serials"] == []
    assert res["blank_father_on_father_cards"] == 0 or res["yellow_cells"] > 0
    assert res["verdict"] == ("VERIFIED" if res["yellow_cells"] == 0 else "NOT VERIFIED")
    assert res["timings_s"]["total"] < 300
