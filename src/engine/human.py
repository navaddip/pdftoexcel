"""Human fix for the cells the engine and the agent could not confirm (or got wrong).

A person types the value they see on the card, or marks that the card prints nothing there, or marks the cell
unreadable. Edits are addressed by page and card index (never by serial, which may itself be wrong).

Order of a save, so that nothing typed is ever lost:
1. validate every edit (if one is invalid nothing changes);
2. append the edits to `<job folder>/human_edits.json` (written to a temporary file, then replaced);
3. apply them to the cards, re-run reconciliation, update `run_log.json` (temporary file, then replace);
4. rewrite the SAME workbook (temporary file, verified by reopening, then replaced).
If step 4 fails because the workbook is open in another program (Microsoft Excel locks it), the edit is kept,
`run_log.json` says `workbook_stale: true` and the caller tells the person to close the file and retry
(`rewrite_workbook`). A later extraction or agent run in the same folder re-applies the saved edits
(`reapply_saved_edits`), so a human edit is never overwritten.
"""

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.engine import card_reader as CR
from src.engine.reconcile import COLUMNS, reconcile

_LOCK = threading.RLock()
EDITS_FILE = "human_edits.json"
MARKS = ("value", "blank", "unreadable")
UNREADABLE_REASON = "Unreadable on the card (marked by a person)"
REL_PREFIX = re.compile(r"^\s*(Husband|Mother|Other)\s*:\s*(.*?)\s*$", re.IGNORECASE)
COL_TO_CELL = {"Serial No": "serial", "Voter ID": "epic", "Name": "name", "Father Name": "rel",
               "Other Relation": "rel", "House No": "house", "Age": "age", "Gender": "gender"}


class EditError(ValueError):
    pass


class JobNotFound(LookupError):
    pass


def atomic_write_text(path: Path, text: str) -> None:
    """Write to `<name>.tmp` next to the file, then replace it (a crash never leaves half a file)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def validate(card: Dict[str, Any], column: str, value: Any, mark: str = "value") -> Tuple[str, Dict[str, Any]]:
    """
    Check one edit against the column's rules. Returns (value as written to the workbook, changes to apply to
    the card). Raises EditError with a message a person can act on.
    mark: "value" (the typed value), "blank" (the card prints nothing here), "unreadable" (stays yellow).
    """
    if column not in COLUMNS:
        raise EditError(f"Unknown column {column!r}")
    if mark not in MARKS:
        raise EditError(f"Unknown mark {mark!r} (use value, blank or unreadable)")
    v = CR.O.norm_spaces(str(value if value is not None else ""))
    rel_type = card.get("relation_type", "")
    if mark == "unreadable":
        if column == "Status":
            raise EditError("Status cannot be marked unreadable: choose Active or Deleted")
        return card["values"].get(column, ""), {"unreadable": True}
    if mark == "blank":
        if column == "Status":
            raise EditError("Status cannot be blank: choose Active or Deleted")
        change: Dict[str, Any] = {"cell": (COL_TO_CELL[column], "")}
        if column == "Father Name" and rel_type != "Father":
            change["relation_type"] = "Father"
        return "", change
    if not v:
        raise EditError(f"{column}: type what the card shows, or choose 'card prints nothing'")
    if column == "Serial No":
        if not CR.is_valid("serial", v):
            raise EditError("Serial No must be a number")
        return v, {"cell": ("serial", v)}
    if column == "Voter ID":
        v = v.replace(" ", "").upper()
        if not CR.is_valid("epic", v):
            raise EditError("Voter ID must look like ABC1234567 (3 letters + 7 digits) or the old AB/12/123/123456 form")
        return v, {"cell": ("epic", v)}
    if column == "Name":
        if not CR.is_valid("name", v):
            raise EditError("Name may contain letters, spaces, dots, apostrophes and hyphens only")
        return v, {"cell": ("name", v)}
    if column == "Father Name":
        if not CR.is_valid("rel", v):
            raise EditError("Father Name may contain letters, spaces, dots, apostrophes and hyphens only")
        # a person reading the card decides the relation: typing a Father Name makes this a Father card
        return v, {"cell": ("rel", v), "relation_type": "Father"}
    if column == "Other Relation":
        m = REL_PREFIX.match(v)
        if not m or not m.group(2):
            raise EditError("Other Relation must look like 'Husband: NAME', 'Mother: NAME' or 'Other: NAME'")
        rel, name = m.group(1).capitalize(), m.group(2)
        if not CR.is_valid("rel", name):
            raise EditError("The relative's name may contain letters, spaces, dots, apostrophes and hyphens only")
        return f"{rel}: {name}", {"cell": ("rel", name), "relation_type": rel}
    if column == "House No":
        if not CR.is_valid("house", v):
            raise EditError("House No may contain letters, digits and / - . , ( ) only")
        return v, {"cell": ("house", v)}
    if column == "Age":
        if not CR.is_valid("age", v):
            raise EditError("Age must be a whole number from 18 to 120")
        return v, {"cell": ("age", v)}
    if column == "Gender":
        g = CR.GENDERS.get(v.lower())
        if not g:
            raise EditError("Gender must be Male, Female or Third Gender")
        return g, {"cell": ("gender", g)}
    if column == "Status":
        s = v.capitalize()
        if s not in ("Active", "Deleted"):
            raise EditError("Status must be Active or Deleted")
        return s, {"status": s}
    raise EditError(f"{column} cannot be edited")


def _apply_change(card: Dict[str, Any], column: str, change: Dict[str, Any], entry: Dict[str, Any]) -> None:
    edits = card.setdefault("human_edits", {})
    if "relation_type" in change:
        card["relation_type"] = change["relation_type"]
    if column in ("Father Name", "Other Relation") and "unreadable" not in change:
        # the two relation columns share one cell: the newer edit replaces the other one
        edits.pop("Other Relation" if column == "Father Name" else "Father Name", None)
    if "cell" in change:
        key, v = change["cell"]
        card["cells"][key].update(value=v, resolved=True, reason="", how="human edit")
    if "status" in change:
        card["values"]["Status"] = change["status"]
        card.get("unresolved", {}).pop("Status", None)
    edits[column] = entry
    CR.derive_row(card)
    card["unreadable"] = not any(card["cells"][k]["value"] for k in ("serial", "epic", "name"))


def apply_edit_to_card(card: Dict[str, Any], column: str, value: Any, who: str = "web", mark: str = "value") -> Dict[str, Any]:
    shown, change = validate(card, column, value, mark)
    entry = {"value": shown, "mark": mark, "old_value": card["values"].get(column, ""),
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "by": who}
    _apply_change(card, column, change, entry)
    return {"page": card["page"], "card": card["card_index"], "card_index": card["card_index"],
            "card_id": card.get("card_id", ""), "serial": card["values"]["Serial No"], "column": column, **entry}


# ---- storage: <job folder>/human_edits.json ------------------------------------------------------------------

def load_saved_edits(out_dir: Any) -> List[Dict[str, Any]]:
    p = Path(out_dir) / EDITS_FILE
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("edits", [])


def _save_edits(out_dir: Path, history: List[Dict[str, Any]]) -> None:
    atomic_write_text(out_dir / EDITS_FILE, json.dumps({"version": 1, "edits": history}, indent=1, ensure_ascii=False))


def reapply_saved_edits(cards: List[Dict[str, Any]], out_dir: Any) -> Dict[str, Any]:
    """
    Put every saved human edit back on the cards of a new extraction/agent run in the same folder (latest edit
    of a cell wins). Called before the agent (so it skips these cells) and again before export.
    """
    saved = load_saved_edits(out_dir)
    by_pos = {(c["page"], c["card_index"]): c for c in cards}
    applied, skipped = 0, []
    for e in saved:
        card = by_pos.get((int(e["page"]), int(e["card"])))
        if card is None:
            skipped.append({**e, "error": "card not found in this run"})
            continue
        try:
            value = e.get("typed", e["value"])
            _, change = validate(card, e["column"], value, e.get("mark", "value"))
        except EditError as err:
            skipped.append({**e, "error": str(err)})
            continue
        entry = {k: e.get(k) for k in ("value", "mark", "old_value", "at", "by")}
        _apply_change(card, e["column"], change, entry)
        applied += 1
    return {"saved": len(saved), "applied": applied, "skipped": skipped}


# ---- save, reconcile, rewrite ---------------------------------------------------------------------------------

def _summary_of(log: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return next((p.get("summary") for p in sorted(log.get("pages", []), key=lambda p: -p.get("page", 0)) if p.get("summary")), None)


def load_log(out_dir: Any) -> Dict[str, Any]:
    p = Path(out_dir) / "run_log.json"
    if not p.exists():
        raise JobNotFound(f"No finished run in {Path(out_dir).name} (run_log.json missing)")
    return json.loads(p.read_text(encoding="utf-8"))


def _reconcile_into(log: Dict[str, Any]) -> Dict[str, Any]:
    cards = log["cards"]
    rec = reconcile(cards, log.get("cover"), _summary_of(log))
    counts = rec["counts"]
    log.update({
        "verdict": rec["verdict"], "checks": rec["checks"],
        "rows": counts["rows"], "active": counts["active"], "deleted": counts["deleted"],
        "active_male": counts["active_male"], "active_female": counts["active_female"],
        "active_third": counts["active_third"], "missing_serials": rec["missing_serials"],
        "repeated_serials": rec["repeated_serials"], "duplicate_epics_active": rec["dup_epics"],
        "father_cards": sum(1 for c in cards if c["relation_type"] == "Father"),
        "blank_father_on_father_cards": sum(1 for c in cards if c["relation_type"] == "Father" and not c["values"]["Father Name"]),
        "unreadable_rows": sum(1 for c in cards if c.get("unreadable")),
    })
    return rec


def _write_log(out: Path, log: Dict[str, Any]) -> None:
    atomic_write_text(out / "run_log.json", json.dumps(log, indent=1, default=str))


def rewrite_workbook(out_dir: Any, log: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Reconcile the saved cards and rewrite + re-verify the same workbook. Returns
    {ok, workbook_written, message, verdict, yellow_cells, reopen_ok, log}. A locked workbook is not an error
    for the edits (they are saved); `workbook_written` is then False and `message` says what to do.
    """
    from src.engine.agent import deleted_readded_suggestions
    from src.engine.run import WorkbookLocked, agent_summary, export_workbook

    out = Path(out_dir)
    with _LOCK:
        log = log if log is not None else load_log(out)
        cards = log["cards"]
        rec = _reconcile_into(log)
        history = log.get("human_edit_log", [])
        meta = {"pdf_name": log.get("pdf", ""), "agent": log.get("agent") or agent_summary(log.get("agent_log", {}), cards),
                "suggestions": deleted_readded_suggestions(cards), "human_edits": history}
        if meta["agent"]:
            meta["agent"] = {**meta["agent"], "still_yellow": sum(len(c["unresolved"]) for c in cards)}
        xlsx = Path(log["output_file"])
        try:
            written, reopen, rewrites = export_workbook(xlsx, cards, rec, cover=log.get("cover"), summary=_summary_of(log), meta=meta)
        except WorkbookLocked as exc:
            log.update({"workbook_stale": True, "verdict": "NOT VERIFIED",
                        "yellow_cells": sum(len(c["unresolved"]) for c in cards)})
            _write_log(out, log)
            return {"ok": True, "workbook_written": False, "message": str(exc), "verdict": log["verdict"],
                    "yellow_cells": log["yellow_cells"], "reopen_ok": False, "checks": rec["checks"], "log": log}
        log.update({"verdict": rec["verdict"], "checks": rec["checks"], "unresolved": written["unresolved"],
                    "yellow_cells": len(written["unresolved"]), "deleted_red_cells": len(written.get("red", [])),
                    "reopen_check": reopen, "workbook_stale": False})
        _write_log(out, log)
        msg = f"Saved. Workbook rewritten and reopened: {'matches' if reopen['ok'] else 'DIFFERS - see Check sheet'}."
        return {"ok": True, "workbook_written": True, "message": msg, "verdict": rec["verdict"],
                "yellow_cells": len(written["unresolved"]), "reopen_ok": reopen["ok"], "rewrites": rewrites,
                "checks": rec["checks"], "log": log}


def apply_edits(out_dir: Any, edits: List[Dict[str, Any]], who: str = "web") -> Dict[str, Any]:
    """
    Apply human edits [{page, card, column, value, mark?}] to a finished run in `out_dir`: validate all, save them
    to human_edits.json, reconcile, rewrite + re-verify the same workbook. If one edit is invalid nothing changes.
    """
    out = Path(out_dir)
    with _LOCK:
        log = load_log(out)
        cards = log["cards"]
        by_pos = {(c["page"], c["card_index"]): c for c in cards}
        errors = []
        for e in edits:
            try:
                card = by_pos.get((int(e["page"]), int(e["card"])))
            except (TypeError, ValueError):
                card = None
            if card is None:
                errors.append({**e, "error": f"card not found (page {e.get('page')}, card {e.get('card')})"})
                continue
            try:
                validate(card, e["column"], e.get("value", ""), e.get("mark") or "value")
            except EditError as err:
                errors.append({**e, "error": str(err)})
        if errors:
            return {"ok": False, "errors": errors}
        applied = []
        for e in edits:
            a = apply_edit_to_card(by_pos[(int(e["page"]), int(e["card"]))], e["column"], e.get("value", ""), who,
                                   e.get("mark") or "value")
            a["typed"] = e.get("value", "")
            applied.append(a)
        history = log.get("human_edit_log", []) + applied
        _save_edits(out, history)              # the edit is on disk before anything else can fail
        log["human_edit_log"] = history
        res = rewrite_workbook(out, log)
        return {**res, "applied": applied}
