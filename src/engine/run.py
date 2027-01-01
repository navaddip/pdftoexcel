"""One PDF in -> one `<pdf_name>_voters.xlsx` out. Extraction, re-checking and reverse verification in one run."""

import concurrent.futures as cf
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

for _var in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # inherited by the worker processes

import pymupdf

from src.engine import agent as AG
from src.engine.excel import verify_written, write_workbook
from src.engine.reconcile import pages_to_rescan, reconcile
from src.engine.worker import init_worker, process_page

VOTER_PAGE_TYPES = ("VOTER_GRID", "ADDITIONS", "DELETIONS", "CORRECTIONS")
ProgressFn = Callable[[str, float, str], None]


def default_workers() -> int:
    env = os.getenv("PDF2XL_WORKERS")
    if env and env.isdigit():
        return max(1, int(env))
    # Measured on an i7-13700H (6P+8E cores, 20 threads), 12 Booth 23 pages: 1 worker 87 s, 8 workers 42 s,
    # 12 workers 48 s, 16 workers 49 s -- beyond ~half the logical CPUs, RapidOCR slows down per crop.
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def output_name(pdf_path: Path) -> str:
    stem = re.sub(r'[<>:"/\\|?*]+', "_", pdf_path.stem).strip() or "roll"
    return f"{stem}_voters.xlsx"


def crashed_page(page: int, mode: str, err: BaseException) -> Dict[str, Any]:
    """Placeholder for a page whose worker raised or died; the agent retries it alone."""
    return {"page": page, "page_type": "ERROR", "cards": [], "card_count": 0, "mode": mode,
            "error": f"{type(err).__name__}: {err}"[:300]}


def _run_pages(pdf: str, pages: List[int], crops_dir: Optional[str], mode: str, workers: int,
               on_done: Callable[[Dict[str, Any]], None]) -> Dict[int, Dict[str, Any]]:
    results: Dict[int, Dict[str, Any]] = {}
    if workers <= 1 or len(pages) <= 1:
        init_worker()
        try:
            for p in pages:
                try:
                    r = process_page(pdf, p - 1, crops_dir, mode)
                except Exception as err:  # one bad page must not lose the others
                    r = crashed_page(p, mode, err)
                results[p] = r
                on_done(r)
        finally:
            # read in this process: close the PDF again (the worker cache would keep it open for the life of the
            # server, blocking deletion of the upload on Windows and leaking memory over a long batch)
            from src.engine.worker import _STATE

            doc = _STATE.get("docs", {}).pop(pdf, None)
            if doc is not None:
                doc.close()
        return results
    with cf.ProcessPoolExecutor(max_workers=min(workers, len(pages)), initializer=init_worker) as ex:
        futs = {ex.submit(process_page, pdf, p - 1, crops_dir, mode): p for p in pages}
        for fut in cf.as_completed(futs):
            try:
                r = fut.result()
            except Exception as err:  # includes BrokenProcessPool when a worker process dies
                r = crashed_page(futs[fut], mode, err)
            results[futs[fut]] = r
            on_done(r)
    return results


def confirm_serials_by_sequence(cards: List[Dict[str, Any]]) -> int:
    """
    A serial that RapidOCR read identically from two image variants (Tesseract misreads these tiny digit
    strings) is accepted only when it is exactly previous+1 and next-1 of neighbours that are themselves
    confirmed by both engines. The printed sequence corroborates a real read; it never supplies a value.
    """
    confirmed = 0
    for k in range(1, len(cards) - 1):
        cell = cards[k]["cells"]["serial"]
        if cell["resolved"]:
            continue
        prev, nxt = cards[k - 1]["cells"]["serial"], cards[k + 1]["cells"]["serial"]
        if not (prev["resolved"] and nxt["resolved"] and prev["value"].isdigit() and nxt["value"].isdigit()):
            continue
        p, n = int(prev["value"]), int(nxt["value"])
        if n - p != 2:
            continue
        rapid_vals = [v for m, v in cell["reads"] if m.startswith("rapid")]
        want = str(p + 1)
        if rapid_vals.count(want) >= 2:
            cell.update(value=want, resolved=True, reason="", how="RapidOCR (2 image variants) + printed sequence")
            cards[k]["values"]["Serial No"] = want
            cards[k]["unresolved"].pop("Serial No", None)
            confirmed += 1
    return confirmed


def row_level_flags(cards: List[Dict[str, Any]], rec: Dict[str, Any]) -> Dict[Tuple[int, str], str]:
    """Yellow cells that come from comparing rows, not from a single card (never on human-edited cells)."""
    extra: Dict[Tuple[int, str], str] = {}
    rep = set(rec["repeated_serials"])
    dup = set(rec["dup_epics"])
    for c in cards:
        edited = c.get("human_edits") or {}
        s = c["values"]["Serial No"]
        if s.isdigit() and int(s) in rep and "Serial No" not in edited:
            extra[(id(c), "Serial No")] = f"Serial {s} appears more than once"
        if c["values"]["Status"] == "Active" and c["values"]["Voter ID"] in dup and "Voter ID" not in edited:
            extra[(id(c), "Voter ID")] = "Duplicate Voter ID among Active rows"
    return extra


class WorkbookLocked(RuntimeError):
    """The workbook could not be replaced because another program (usually Microsoft Excel) has it open."""


def export_workbook(xlsx: Path, cards: List[Dict[str, Any]], rec: Dict[str, Any], cover: Optional[Dict[str, Any]],
                    summary: Optional[Dict[str, Any]], meta: Dict[str, Any], max_rewrites: int = 2):
    """
    Write the workbook to a temporary file next to it, reopen it and compare it with the extraction (rewrite
    and verify again if it differs: agent trigger "Excel differs after reopening"), then replace the real file.
    A half-written workbook is never left behind. Raises WorkbookLocked if the file is open in another program.
    Returns (written, reopen_check, rewrites_log).
    """
    rewrites: List[Dict[str, Any]] = []
    extra = row_level_flags(cards, rec)
    tmp = xlsx.with_name(f"~saving_{xlsx.name}")
    try:
        for attempt in range(max_rewrites + 1):
            written = write_workbook(tmp, cards, rec, cover, summary, extra, meta)
            rec["_reopen_row"] = meta.get("reopen_check_row")
            reopen = verify_written(tmp, cards, rec)
            if reopen["ok"]:
                break
            rewrites.append({"attempt": attempt + 1, "problems": reopen["problems"][:5]})
        try:
            os.replace(tmp, xlsx)
        except PermissionError as exc:
            raise WorkbookLocked(
                f"{xlsx.name} is open in another program (Microsoft Excel?), so it could not be rewritten. "
                "Your edits are saved. Close the file and press Retry (or save again).") from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    if not reopen["ok"]:
        rec["verdict"] = "NOT VERIFIED"
    return written, reopen, rewrites


def agent_summary(agent_log: Dict[str, Any], cards: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not agent_log:
        return {}
    return {"cleared": len(agent_log.get("updates", [])), "confirmed": len(agent_log.get("confirmed", [])),
            "still_yellow": sum(len(c["unresolved"]) for c in cards),
            "pages_replaced": len(agent_log.get("pages_replaced", [])), "elapsed_s": agent_log.get("elapsed_s", 0),
            "time_limit_s": agent_log.get("time_limit_s", 0), "stopped": agent_log.get("stopped", "")}


def _page_quality(r: Dict[str, Any]) -> Tuple[int, int]:
    """Higher is better: more cards, then fewer unresolved cells."""
    return (len(r.get("cards", [])), -sum(len(c["unresolved"]) for c in r.get("cards", [])))


def run_single_pdf(pdf_path: Any, out_dir: Any, progress: Optional[ProgressFn] = None,
                   workers: Optional[int] = None, save_crops: bool = True,
                   agent_seconds: Optional[float] = None, use_agent: bool = True,
                   approve_layout: bool = False) -> Dict[str, Any]:
    pdf = Path(pdf_path).resolve()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    crops_dir = str(out / "crops") if save_crops else None
    workers = workers or default_workers()
    timings: Dict[str, float] = {}
    emit = progress or (lambda stage, pct, msg: None)
    t_all = time.perf_counter()

    with pymupdf.open(str(pdf)) as doc:
        n_pages = len(doc)

    # ---- Stage 1: every page in parallel (load native scan, detect cards once, read all cards) --------
    t0 = time.perf_counter()
    done = [0]

    def on_page(r):
        done[0] += 1
        emit("EXTRACT", 2 + 78 * done[0] / n_pages,
             f"Page {r['page']}/{n_pages}: {r['page_type']} ({r.get('card_count', 0)} cards)")

    emit("EXTRACT", 1, f"Reading {n_pages} pages with {workers} workers...")
    page_res = _run_pages(str(pdf), list(range(1, n_pages + 1)), crops_dir, "normal", workers, on_page)
    timings["extract_pages"] = time.perf_counter() - t0

    def assemble():
        cards = []
        for p in sorted(page_res):
            cards.extend(sorted(page_res[p].get("cards", []), key=lambda c: c["card_index"]))
        cover = next((page_res[p]["cover"] for p in sorted(page_res) if page_res[p].get("cover", {}).get("found")), None)
        if cover is None:
            cover = next((page_res[p]["cover"] for p in sorted(page_res) if page_res[p].get("cover")), None)
        summary = next((page_res[p]["summary"] for p in sorted(page_res, reverse=True) if page_res[p].get("summary")), None)
        return cards, cover, summary

    # ---- Stage 2: reconcile; rescan pages/serials that do not match -------------------------------
    t0 = time.perf_counter()
    cards, cover, summary = assemble()
    seq_confirmed = confirm_serials_by_sequence(cards)
    rec = reconcile(cards, cover, summary)
    voter_pages = [p for p, r in page_res.items() if r["page_type"] in VOTER_PAGE_TYPES or r.get("cards")]
    rescan_log: List[Dict[str, Any]] = []
    todo = pages_to_rescan(cards, rec, voter_pages)
    timings["reconcile"] = time.perf_counter() - t0
    if todo:
        t0 = time.perf_counter()
        emit("RESCAN", 82, f"Rescanning {len(todo)} page(s): " + ", ".join(f"p{p} ({w})" for p, w in sorted(todo.items())[:6]))
        again = _run_pages(str(pdf), sorted(todo), crops_dir, "rescan", workers, lambda r: None)
        for p, r in again.items():
            before = _page_quality(page_res[p])
            after = _page_quality(r)
            used = after > before
            rescan_log.append({"page": p, "reason": todo[p], "cards_before": before[0], "cards_after": after[0],
                               "unresolved_before": -before[1], "unresolved_after": -after[1], "used": used,
                               "note": r.get("detect_note", "")})
            if used:
                page_res[p] = r
        cards, cover, summary = assemble()
        seq_confirmed = confirm_serials_by_sequence(cards)
        rec = reconcile(cards, cover, summary)
        timings["rescan"] = time.perf_counter() - t0

    # Human edits saved in this folder by an earlier run are put back first: the agent skips these cells and
    # nothing below overwrites them (src/engine/human.py, human_edits.json).
    from src.engine import human as HU

    human_reapplied = HU.reapply_saved_edits(cards, out)
    if human_reapplied["applied"]:
        rec = reconcile(cards, cover, summary)

    # ---- Stage 3: re-verification agent (rule-based; re-reads only what failed) ----------------------
    agent_log: Dict[str, Any] = {}
    if use_agent:
        t0 = time.perf_counter()
        emit("AGENT", 84, "Re-verification agent: re-reading unresolved cells...")
        agent_log = AG.run_agent(str(pdf), page_res, cards, cover, summary, rec, str(out), workers, agent_seconds,
                                 approve_layout=approve_layout)
        timings["agent"] = time.perf_counter() - t0
        if agent_log.get("stopped") == "unknown_layout":
            # stop this file: nothing is exported until a person has looked at the sample pages
            timings["total"] = time.perf_counter() - t_all
            stop = {"pdf": pdf.name, "output_file": "", "verdict": "STOPPED: unknown layout (approval needed)",
                    "samples": agent_log.get("samples", []), "timings_s": {k: round(v, 1) for k, v in timings.items()},
                    "rows": 0, "active": 0, "deleted": 0, "yellow_cells": 0, "checks": [], "cards": []}
            (out / "run_log.json").write_text(json.dumps({**stop, "agent_log": agent_log,
                                                          "pages": [{k: v for k, v in r.items() if k != "cards"} for _, r in sorted(page_res.items())]},
                                                         indent=1, default=str), encoding="utf-8")
            emit("STOPPED", 100, "Unknown layout: sample pages saved for approval")
            return stop
        cards, cover, summary = assemble()
        confirm_serials_by_sequence(cards)
        seq_confirmed = sum(1 for c in cards if c["cells"]["serial"].get("how", "").endswith("printed sequence"))
        if human_reapplied["saved"]:
            human_reapplied = HU.reapply_saved_edits(cards, out)   # a page the agent replaced gets its edits back
        rec = reconcile(cards, cover, summary)

    # ---- Stage 4: write the one workbook, reopen it and verify (rewrite if it differs) ----------------
    t0 = time.perf_counter()
    emit("WRITE", 92, "Writing workbook...")
    xlsx = out / output_name(pdf)
    human_log = HU.load_saved_edits(out)
    meta: Dict[str, Any] = {"pdf_name": pdf.name, "agent": agent_summary(agent_log, cards),
                            "suggestions": AG.deleted_readded_suggestions(cards), "human_edits": human_log}
    written, reopen, rewrites = export_workbook(xlsx, cards, rec, cover, summary, meta)
    timings["write_excel_and_verify"] = time.perf_counter() - t0
    if agent_log:
        agent_log["excel_rewrites"] = rewrites
    timings["total"] = time.perf_counter() - t_all

    # Per-stage CPU seconds summed over pages (shows where worker time goes)
    cpu: Dict[str, float] = {}
    for r in page_res.values():
        for k, v in r.get("timings", {}).items():
            cpu[k] = cpu.get(k, 0.0) + v

    counts = rec["counts"]
    father_cards = [c for c in cards if c["relation_type"] == "Father"]
    blank_father = sum(1 for c in father_cards if not c["values"]["Father Name"])
    yellow_cells = len(written["unresolved"])
    summary_out = {
        "pdf": pdf.name,
        "output_file": str(xlsx),
        "verdict": rec["verdict"],
        "rows": counts["rows"],
        "active": counts["active"],
        "deleted": counts["deleted"],
        "active_male": counts["active_male"],
        "active_female": counts["active_female"],
        "active_third": counts["active_third"],
        "father_cards": len(father_cards),
        "blank_father_on_father_cards": blank_father,
        "yellow_cells": yellow_cells,
        "deleted_red_cells": len(written.get("red", [])),
        "unreadable_rows": sum(1 for c in cards if c.get("unreadable")),
        "serials_confirmed_by_sequence": seq_confirmed,
        "missing_serials": rec["missing_serials"],
        "repeated_serials": rec["repeated_serials"],
        "duplicate_epics_active": rec["dup_epics"],
        "cover": cover,
        "workers": workers,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "worker_cpu_s": {k: round(v, 1) for k, v in sorted(cpu.items(), key=lambda kv: -kv[1])},
        "reopen_check": reopen,
        "agent": agent_summary(agent_log, cards),
    }
    log = {
        **summary_out,
        "checks": rec["checks"],
        "pages": [{k: v for k, v in page_res[p].items() if k != "cards"} for p in sorted(page_res)],
        "rescans": rescan_log,
        "agent_log": agent_log,
        "unresolved": written["unresolved"],
        "human_edit_log": human_log,
        "human_edits_reapplied": human_reapplied,
        "workbook_stale": False,
        "cards": cards,
    }
    HU.atomic_write_text(out / "run_log.json", json.dumps(log, indent=1, default=str))
    emit("DONE", 100, f"{rec['verdict']}: {counts['rows']} rows ({counts['active']} Active, {counts['deleted']} Deleted), "
                      f"{yellow_cells} yellow cells")
    return {**summary_out, "cards": cards, "checks": rec["checks"], "summary": summary}
