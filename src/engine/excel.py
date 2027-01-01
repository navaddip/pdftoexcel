"""Write the single deliverable: `<pdf_name>_voters.xlsx` with sheets "Voters" and "Check"."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.engine.reconcile import COLUMNS

YELLOW = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
# red zone: every Deleted row is light red; its cells that could not be confirmed are darker red (no fix needed)
DELETED_ROW = PatternFill(start_color="FDE2E2", end_color="FDE2E2", fill_type="solid")
DELETED_UNREAD = PatternFill(start_color="F4A6A6", end_color="F4A6A6", fill_type="solid")
HEADER_FILL = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
PASS_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
FAIL_FILL = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
WHITE_BOLD = Font(bold=True, color="FFFFFF")
TEXT_COLS = ("Voter ID", "House No")


def _cell_value(col: str, v: str) -> Any:
    if col in ("Serial No", "Age") and str(v).isdigit():
        return int(v)
    return v


def row_flags(card: Dict[str, Any], extra: Dict[Tuple[int, str], str]) -> Dict[str, str]:
    flags = dict(card["unresolved"])
    for (key, col), why in extra.items():
        if key == id(card):
            flags.setdefault(col, why)
    return flags


def write_workbook(path: Path, cards: List[Dict[str, Any]], rec: Dict[str, Any], cover: Optional[Dict[str, Any]],
                   summary: Optional[Dict[str, Any]], extra_flags: Dict[Tuple[int, str], str],
                   meta: Dict[str, Any]) -> Dict[str, Any]:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Voters"
    for ci, col in enumerate(COLUMNS, start=1):
        c = ws.cell(1, ci, col)
        c.font = WHITE_BOLD
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center")
    unresolved_list: List[Dict[str, Any]] = []
    red_list: List[Dict[str, Any]] = []
    for ri, card in enumerate(cards, start=2):
        flags = row_flags(card, extra_flags)
        deleted = card["values"].get("Status") == "Deleted"
        red = card.get("deleted_unread") or {}
        for ci, col in enumerate(COLUMNS, start=1):
            cell = ws.cell(ri, ci, _cell_value(col, card["values"][col]))
            if col in TEXT_COLS:
                cell.number_format = "@"
            if col in flags or (card.get("unreadable") and not deleted):
                cell.fill = YELLOW
            elif deleted:
                cell.fill = DELETED_UNREAD if (col in red or card.get("unreadable")) else DELETED_ROW
        for col, why in red.items():
            red_list.append({"row": ri, "serial": card["values"]["Serial No"], "page": card["page"], "card": card["card_index"],
                             "column": col, "value": card["values"].get(col, ""), "reason": why})
        for col, why in flags.items():
            unresolved_list.append({
                "row": ri, "serial": card["values"]["Serial No"], "page": card["page"], "card": card["card_index"],
                "column": col, "value": card["values"].get(col, ""), "reason": why,
                "reads": _reads_for(card, col),
            })
    widths = {"Serial No": 9, "Voter ID": 14, "Name": 32, "Father Name": 30, "House No": 12, "Age": 6,
              "Gender": 13, "Other Relation": 36, "Status": 9}
    for ci, col in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(ci)].width = widths[col]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{max(1, len(cards) + 1)}"

    ck = wb.create_sheet("Check")
    _write_check(ck, rec, cover, summary, unresolved_list, meta, red_list)
    wb.save(str(path))
    return {"unresolved": unresolved_list, "red": red_list}


def _reads_for(card: Dict[str, Any], col: str) -> str:
    key = {"Serial No": "serial", "Voter ID": "epic", "Name": "name", "Father Name": "rel", "Other Relation": "rel",
           "House No": "house", "Age": "age", "Gender": "gender"}.get(col)
    if col == "Status":
        return "; ".join(f"{m}={v!r}" for m, v in card.get("badge_reads", [])) + f"; stamp={card.get('stamp_score', 0)}"
    if not key:
        return ""
    return "; ".join(f"{m}={v!r}" for m, v in card["cells"][key]["reads"])


def _write_check(ws, rec, cover, summary, unresolved_list, meta, red_list=()):
    bold = Font(bold=True)
    ws["A1"] = "Verdict"
    ws["A1"].font = bold
    ws["B1"] = rec["verdict"]
    ws["B1"].font = Font(bold=True, size=14, color="006100" if rec["verdict"] == "VERIFIED" else "9C0006")
    ws["B1"].fill = PASS_FILL if rec["verdict"] == "VERIFIED" else FAIL_FILL
    ws["A2"] = "Source PDF"
    ws["B2"] = meta.get("pdf_name", "")
    ws["A3"] = "First page (printed)"
    if cover and cover.get("found"):
        ws["B3"] = (f"Serials {cover['start_serial']}-{cover['end_serial']}; Male {cover['male']}, Female {cover['female']}, "
                    f"Third Gender {cover['third']}, Net total {cover['net_total']}")
    else:
        ws["B3"] = (cover or {}).get("note", "not read")
    ws["A4"] = "Summary page (printed)"
    if summary:
        ws["B4"] = ", ".join(f"{k}={summary.get(k)}" for k in (
            "mother_total", "additions_total", "deletions_total", "net_male", "net_female", "net_third", "net_total"))
    else:
        ws["B4"] = "not found"

    r = 6
    for ci, h in enumerate(["Check", "Expected", "Extracted", "Result", "Detail"], start=1):
        c = ws.cell(r, ci, h)
        c.font = WHITE_BOLD
        c.fill = HEADER_FILL
    for chk in rec["checks"]:
        r += 1
        ws.cell(r, 1, chk["check"])
        ws.cell(r, 2, str(chk["expected"]))
        ws.cell(r, 3, str(chk["extracted"]))
        res = ws.cell(r, 4, chk["result"])
        res.fill = PASS_FILL if chk["result"] == "PASS" else (FAIL_FILL if chk["result"] == "FAIL" else PatternFill())
        ws.cell(r, 5, chk.get("note", ""))
    r += 1
    meta["reopen_check_row"] = r  # filled in after the workbook is reopened and verified

    ag = meta.get("agent")
    if ag:
        r += 2
        ws.cell(r, 1, "Re-verification agent").font = bold
        for label, val in (("Cells cleared (Tesseract and RapidOCR agree on a new crop)", ag.get("cleared", 0)),
                           ("Values confirmed on re-read", ag.get("confirmed", 0)),
                           ("Cells still yellow after up to 5 attempts", ag.get("still_yellow", 0)),
                           ("Pages re-read and replaced", ag.get("pages_replaced", 0)),
                           ("Agent time (s) / limit (s)", f"{ag.get('elapsed_s', 0)} / {ag.get('time_limit_s', 0)}"),
                           ("Stopped early", ag.get("stopped", "") or "no")):
            r += 1
            ws.cell(r, 1, label)
            ws.cell(r, 2, str(val))
    sugg = meta.get("suggestions") or []
    if sugg:
        r += 2
        ws.cell(r, 1, f"Suggestions ({len(sugg)}) - not applied, nothing was copied").font = bold
        for s in sugg:
            r += 1
            ws.cell(r, 1, f"Voter ID {s['voter_id']}: Deleted serial {s['deleted_serial']}, Active serial {s['active_serial']}")
            ws.cell(r, 5, s["note"])
    edits = meta.get("human_edits") or []
    if edits:
        r += 2
        ws.cell(r, 1, f"Human-edited cells ({len(edits)})").font = bold
        for e in edits:
            r += 1
            ws.cell(r, 1, f"Serial {e['serial']} {e['column']}")
            ws.cell(r, 2, str(e.get("old_value", "")))
            ws.cell(r, 3, str(e["value"]))
            ws.cell(r, 5, f"edited {e.get('at', '')}")

    r += 2
    ws.cell(r, 1, f"Unresolved cells ({len(unresolved_list)})").font = bold
    r += 1
    for ci, h in enumerate(["Excel row", "Serial No", "Page", "Card", "Column", "Value", "Reason", "OCR reads"], start=1):
        c = ws.cell(r, ci, h)
        c.font = WHITE_BOLD
        c.fill = HEADER_FILL
    for u in unresolved_list:
        r += 1
        for ci, key in enumerate(["row", "serial", "page", "card", "column", "value", "reason", "reads"], start=1):
            ws.cell(r, ci, u[key])

    r += 2
    ws.cell(r, 1, f"Deleted rows: cells not confirmed ({len(red_list)}) - red zone, not needed for VERIFIED").font = bold
    ws.cell(r, 1).fill = DELETED_UNREAD
    r += 1
    ws.cell(r, 1, "Deleted voters are listed (light red rows). A doubtful value on a deleted row is of no use, so it is "
                  "marked red instead of yellow; Serial No and Status of deleted rows are still checked (yellow if doubtful).")
    for u in red_list:
        r += 1
        for ci, key in enumerate(["row", "serial", "page", "card", "column", "value", "reason"], start=1):
            ws.cell(r, ci, u[key])
    for ci, w in enumerate([44, 22, 22, 14, 60, 18, 40, 90], start=1):
        ws.column_dimensions[get_column_letter(ci)].width = w


def verify_written(path: Path, cards: List[Dict[str, Any]], rec: Dict[str, Any]) -> Dict[str, Any]:
    """Reverse check: reopen the saved workbook and compare it with what was extracted."""
    wb = openpyxl.load_workbook(str(path))
    ws = wb["Voters"]
    problems: List[str] = []
    header = [ws.cell(1, c).value for c in range(1, len(COLUMNS) + 1)]
    if header != COLUMNS:
        problems.append(f"header {header}")
    if ws.max_row - 1 != len(cards):
        problems.append(f"{ws.max_row - 1} data rows vs {len(cards)} cards")
    for ri, card in enumerate(cards, start=2):
        for ci, col in enumerate(COLUMNS, start=1):
            got = ws.cell(ri, ci).value
            got = "" if got is None else str(got)
            if got != str(card["values"][col]):
                problems.append(f"row {ri} {col}: {got!r} != {card['values'][col]!r}")
                break
        if len(problems) > 20:
            break
    statuses = {str(ws.cell(ri, 9).value) for ri in range(2, ws.max_row + 1)}
    if not statuses <= {"Active", "Deleted"}:
        problems.append(f"unexpected Status values {sorted(statuses)}")
    for ri in range(2, ws.max_row + 1):
        for col_i in (2, 5):
            if ws.cell(ri, col_i).number_format != "@":
                problems.append(f"row {ri} column {col_i} not stored as text")
                break
    ok = not problems
    ck = wb["Check"]
    r = rec.get("_reopen_row")
    if r:
        ck.cell(r, 1, "Reopened workbook matches extraction (rows, columns, values, text formats)")
        ck.cell(r, 2, f"{len(cards)} rows")
        ck.cell(r, 3, f"{ws.max_row - 1} rows")
        res = ck.cell(r, 4, "PASS" if ok else "FAIL")
        res.fill = PASS_FILL if ok else FAIL_FILL
        ck.cell(r, 5, "; ".join(problems[:5]))
        if not ok:
            ck["B1"] = "NOT VERIFIED"
            ck["B1"].fill = FAIL_FILL
        wb.save(str(path))
    return {"ok": ok, "problems": problems}
