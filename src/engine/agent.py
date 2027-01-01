"""Re-verification agent: a rule-based loop that runs after extraction and rescan, before the workbook is written.

No LLM decides any value. The agent only re-reads what failed, with methods the extraction did not use, and
accepts a value only when Tesseract and RapidOCR agree on the same new crop and validation passes.

This module builds the work list (what failed and which action answers it) and, in later steps, executes it.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

VOTER_PAGE_TYPES = ("VOTER_GRID", "ADDITIONS", "DELETIONS", "CORRECTIONS")

# trigger -> action (the table in docs/REVERIFY_AGENT.md)
TRIGGERS: Dict[str, str] = {
    "counts_unreadable": "Re-crop the first page / summary page, more OCR variants, compare the two pages",
    "unknown_page": "Deskew, rotate, reclassify",
    "worker_crashed": "Retry that page alone",
    "fewer_cards": "New detection settings, rebuild grid slots",
    "serial_missing_or_repeated": "Re-read that page and its neighbours",
    "engines_disagree": "Re-read that field with new crops",
    "blank_or_invalid": "Wider crop, higher zoom, gamma",
    "stamp_covers_text": "Several stamp-removal variants",
    "duplicate_active_voter_id": "Re-read both cards",
    "excel_differs": "Rewrite, verify again",
    "unknown_layout": "Stop this file and show sample crops for approval",
}

# workbook column -> card cell key
COL_TO_CELL = {"Serial No": "serial", "Voter ID": "epic", "Name": "name", "Father Name": "rel",
               "Other Relation": "rel", "House No": "house", "Age": "age", "Gender": "gender"}
BLANK_REASONS = ("No valid read", "Not readable", "Label not found", "Relation label not readable",
                 "Father Name blank on a Father card")
MAX_ATTEMPTS = 5


@dataclass
class Task:
    trigger: str
    scope: str                      # "doc" | "page" | "cell"
    page: Optional[int] = None
    card_index: Optional[int] = None
    column: Optional[str] = None
    detail: str = ""
    action: str = ""
    attempts: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if not self.action:
            self.action = TRIGGERS[self.trigger]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _int(v: Any) -> Optional[int]:
    s = str(v or "").strip()
    return int(s) if s.isdigit() else None


def is_human(card: Dict[str, Any], column: str) -> bool:
    """A cell a person has edited is never touched again by the agent."""
    return column in (card.get("human_edits") or {})


def grid_holes(cards: List[Dict[str, Any]]) -> int:
    """
    Empty grid slots BEFORE the last card of a page (reading order). A page that ends a section may end in a
    partial row; a hole in the middle means the detector missed a card.
    """
    if len(cards) < 3:
        return 0
    boxes = [c["bbox"] for c in cards]
    med_w = sorted(b[2] for b in boxes)[len(boxes) // 2]
    med_h = sorted(b[3] for b in boxes)[len(boxes) // 2]

    def clusters(vals: List[float], tol: float) -> List[float]:
        out: List[List[float]] = []
        for v in sorted(vals):
            if out and abs(v - sum(out[-1]) / len(out[-1])) <= tol:
                out[-1].append(v)
            else:
                out.append([v])
        return [sum(c) / len(c) for c in out]

    cols = clusters([b[0] for b in boxes], med_w * 0.45)
    rows = clusters([b[1] for b in boxes], med_h * 0.45)
    filled = set()
    for b in boxes:
        r = min(range(len(rows)), key=lambda k: abs(rows[k] - b[1]))
        c = min(range(len(cols)), key=lambda k: abs(cols[k] - b[0]))
        filled.add((r, c))
    last = max(filled)
    return sum(1 for r in range(len(rows)) for c in range(len(cols)) if (r, c) < last and (r, c) not in filled)


def serial_pages(cards: List[Dict[str, Any]], rec: Dict[str, Any], voter_pages: List[int]) -> Dict[int, str]:
    """Pages holding (or bordering) a missing or repeated serial, plus their voter-page neighbours."""
    by_page: Dict[int, List[int]] = {}
    for c in cards:
        s = _int(c["values"]["Serial No"]) if c["cells"]["serial"]["resolved"] else None
        if s is not None:
            by_page.setdefault(c["page"], []).append(s)
    ranges = {p: (min(v), max(v)) for p, v in by_page.items()}
    hit: Dict[int, str] = {}
    for m in rec.get("missing_serials", []):
        pages = [p for p, (lo, hi) in ranges.items() if lo <= m <= hi]
        if not pages:
            before = [p for p, (lo, hi) in ranges.items() if hi < m]
            after = [p for p, (lo, hi) in ranges.items() if lo > m]
            pages = ([max(before, key=lambda p: ranges[p][1])] if before else []) + \
                    ([min(after, key=lambda p: ranges[p][0])] if after else [])
        for p in pages:
            hit.setdefault(p, f"missing serial {m}")
    rep = set(rec.get("repeated_serials", []))
    for c in cards:
        s = _int(c["values"]["Serial No"])
        if s in rep:
            hit.setdefault(c["page"], f"repeated serial {s}")
    out = dict(hit)
    vp = sorted(voter_pages)
    for p, why in hit.items():
        if p in vp:
            k = vp.index(p)
            for q in vp[max(0, k - 1):k + 2]:
                out.setdefault(q, f"neighbour of page {p} ({why})")
    return {p: w for p, w in out.items() if p in voter_pages}


def unknown_layout(page_res: Dict[int, Dict[str, Any]], cover: Optional[Dict[str, Any]]) -> bool:
    """No first-page counts and not a single page with voter cards: this is not a layout the engine knows."""
    with_cards = [p for p, r in page_res.items() if r.get("cards")]
    return not with_cards and not (cover and cover.get("found"))


def summary_inconsistent(summary: Optional[Dict[str, Any]], rec: Dict[str, Any]) -> str:
    """Why the summary page as read cannot be right (its own arithmetic, or a failing summary check), or ''."""
    if not summary:
        return ""
    warn = [w for w in summary.get("parse_warnings", []) if "arithmetic" in w.lower()]
    if warn:
        return warn[0]
    bad = [c["check"] for c in rec.get("checks", []) if c["check"].startswith("Summary") and c["result"] == "FAIL"]
    return bad[0] if bad else ""


def _summary_consistent(s: Dict[str, Any]) -> bool:
    keys = ("mother_total", "additions_total", "deletions_total", "net_total")
    if any(s.get(k) is None for k in keys):
        return False
    if s["mother_total"] + s["additions_total"] - s["deletions_total"] != s["net_total"]:
        return False
    for part in ("mother", "net"):
        vals = [s.get(f"{part}_{g}") for g in ("male", "female", "third")]
        if all(v is not None for v in vals) and sum(vals) != s[f"{part}_total"]:
            return False
    return True


def _cell_trigger(card: Dict[str, Any], column: str, reason: str, dup_epics: set, rep_serials: set) -> str:
    stamped = card["values"].get("Status") == "Deleted" or card.get("stamp_score", 0) >= 250
    if column == "Voter ID" and card["values"]["Voter ID"] in dup_epics and card["values"]["Status"] == "Active":
        return "duplicate_active_voter_id"
    if column == "Serial No":
        return "serial_missing_or_repeated"
    if stamped:
        return "stamp_covers_text"
    if reason in BLANK_REASONS or not card["values"].get(column):
        return "blank_or_invalid"
    return "engines_disagree"


def build_work_list(page_res: Dict[int, Dict[str, Any]], cards: List[Dict[str, Any]],
                    cover: Optional[Dict[str, Any]], summary: Optional[Dict[str, Any]],
                    rec: Dict[str, Any], reopen: Optional[Dict[str, Any]] = None) -> List[Task]:
    """Every failure the run left behind, mapped to the agent action that answers it (see TRIGGERS)."""
    tasks: List[Task] = []
    if unknown_layout(page_res, cover):
        return [Task("unknown_layout", "doc", detail="no first-page counts and no page with voter cards")]

    # ---- document level ----------------------------------------------------------------------------
    if not (cover and cover.get("found")):
        tasks.append(Task("counts_unreadable", "doc", detail="first-page counts: " + ((cover or {}).get("note") or "not read")))
    net = ("net_male", "net_female", "net_third", "net_total")
    if not summary or any(summary.get(k) is None for k in net):
        tasks.append(Task("counts_unreadable", "doc", detail="summary page net counts not read"))
    elif summary_inconsistent(summary, rec):
        tasks.append(Task("counts_unreadable", "doc", detail="summary page figures inconsistent: " + summary_inconsistent(summary, rec)))
    if reopen is not None and not reopen.get("ok", True):
        tasks.append(Task("excel_differs", "doc", detail=f"{len(reopen.get('mismatches', []))} cell(s) differ after reopening"))

    # ---- page level ----------------------------------------------------------------------------------
    voter_pages = [p for p, r in page_res.items() if r.get("page_type") in VOTER_PAGE_TYPES or r.get("cards")]
    for p in sorted(page_res):
        r = page_res[p]
        if r.get("error"):
            tasks.append(Task("worker_crashed", "page", page=p, detail=str(r["error"])[:200]))
        elif r.get("page_type") == "UNKNOWN" and not r.get("cards"):
            tasks.append(Task("unknown_page", "page", page=p, detail="page class UNKNOWN, no cards"))
        elif r.get("cards"):
            holes = grid_holes(r["cards"])
            if holes:
                tasks.append(Task("fewer_cards", "page", page=p, detail=f"{holes} empty grid slot(s) before the last card"))
    for p, why in sorted(serial_pages(cards, rec, voter_pages).items()):
        tasks.append(Task("serial_missing_or_repeated", "page", page=p, detail=why))

    # ---- cell level ----------------------------------------------------------------------------------
    dup = set(rec.get("dup_epics", []))
    rep = set(rec.get("repeated_serials", []))
    for c in cards:
        cols = dict(c.get("unresolved", {}))
        if c["values"]["Status"] == "Active" and c["values"]["Voter ID"] in dup:
            cols.setdefault("Voter ID", "Duplicate Voter ID among Active rows")
        s = _int(c["values"]["Serial No"])
        if s in rep:
            cols.setdefault("Serial No", f"Serial {s} appears more than once")
        for col, reason in cols.items():
            if col == "Status" or is_human(c, col):
                continue
            tasks.append(Task(_cell_trigger(c, col, reason, dup, rep), "cell", page=c["page"],
                              card_index=c["card_index"], column=col, detail=reason))
    return tasks


DEFAULT_TIME_LIMIT_S = 120.0


def time_limit_s(value: Optional[float] = None) -> float:
    """Agent time limit: argument > PDF2XL_AGENT_SECONDS > 120 s."""
    import os

    if value is not None:
        return float(value)
    env = os.getenv("PDF2XL_AGENT_SECONDS", "")
    try:
        return float(env) if env else DEFAULT_TIME_LIMIT_S
    except ValueError:
        return DEFAULT_TIME_LIMIT_S


# ------------------------------------------------------------------------------------------------------
# Document / page recovery (step 3)
# ------------------------------------------------------------------------------------------------------

def page_cards(page_res: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in sorted(page_res):
        out.extend(sorted(page_res[p].get("cards", []), key=lambda c: c["card_index"]))
    return out


def serial_problems(cards: List[Dict[str, Any]], cover: Optional[Dict[str, Any]]) -> int:
    """Missing + repeated + out-of-range serials (the quantity a page re-read must not make worse)."""
    from src.engine.reconcile import reconcile

    rec = reconcile(cards, cover, None)
    return len(rec["missing_serials"]) + len(rec["repeated_serials"]) + len(rec.get("out_of_range_serials", []))


def _process_alone(pdf: str, page: int, crops_dir: Optional[str], mode: str, timeout: float) -> Dict[str, Any]:
    """Run one page in its own single-worker process (a crash there cannot take the main run down)."""
    import concurrent.futures as cf

    from src.engine.run import crashed_page
    from src.engine.worker import init_worker, process_page

    try:
        with cf.ProcessPoolExecutor(max_workers=1, initializer=init_worker) as ex:
            return ex.submit(process_page, pdf, page - 1, crops_dir, mode).result(timeout=max(5.0, timeout))
    except Exception as err:
        return crashed_page(page, mode, err)


def _try_page(page_res: Dict[int, Dict[str, Any]], cover: Optional[Dict[str, Any]], page: int,
              new: Dict[str, Any], trigger: str) -> Tuple[bool, str]:
    """Keep a re-read page only if it is better: no crash, more cards or fewer serial problems, never worse."""
    old = page_res.get(page, {})
    if new.get("error"):
        return False, "retry failed: " + new["error"]
    if old.get("error"):
        return True, "page read after retry"
    n_old, n_new = len(old.get("cards", [])), len(new.get("cards", []))
    if trigger == "unknown_page":
        ok = new.get("page_type") != "UNKNOWN" or n_new > n_old
        return ok, f"class {old.get('page_type')} -> {new.get('page_type')}, cards {n_old} -> {n_new}"
    trial = dict(page_res)
    trial[page] = new
    before = serial_problems(page_cards(page_res), cover)
    after = serial_problems(page_cards(trial), cover)
    unres_old = sum(len(c["unresolved"]) for c in old.get("cards", []))
    unres_new = sum(len(c["unresolved"]) for c in new.get("cards", []))
    better = after < before or (after == before and n_new > n_old) or \
        (after == before and n_new == n_old and unres_new < unres_old and trigger == "serial_missing_or_repeated")
    return better and after <= before, f"cards {n_old} -> {n_new}, serial problems {before} -> {after}"


def recover_pages(pdf: str, page_res: Dict[int, Dict[str, Any]], cover: Optional[Dict[str, Any]],
                  tasks: List[Task], crops_dir: Optional[str], workers: int, deadline: float,
                  log: Dict[str, Any]) -> None:
    import time

    from src.engine.run import _run_pages

    mode_of = {"worker_crashed": "normal", "unknown_page": "agent_rotate", "fewer_cards": "agent_detect",
               "serial_missing_or_repeated": "agent_detect"}
    todo: Dict[int, Task] = {}
    for t in tasks:
        if t.scope == "page" and t.page not in todo:
            todo[t.page] = t
    if not todo:
        return
    crashed = [p for p, t in todo.items() if t.trigger == "worker_crashed"]
    others = [p for p in todo if p not in crashed]
    results: Dict[int, Dict[str, Any]] = {}
    for p in crashed:                                   # one page at a time, each in its own process
        if time.time() > deadline:
            break
        results[p] = _process_alone(pdf, p, crops_dir, "normal", deadline - time.time())
        if results[p].get("error"):                     # second retry with the rescan detector
            results[p] = _process_alone(pdf, p, crops_dir, "rescan", deadline - time.time())
    by_mode: Dict[str, List[int]] = {}
    for p in others:
        by_mode.setdefault(mode_of[todo[p].trigger], []).append(p)
    for mode, pages in by_mode.items():
        if time.time() > deadline:
            break
        results.update(_run_pages(pdf, sorted(pages), crops_dir, mode, workers, lambda r: None))
    for p in sorted(todo):
        t = todo[p]
        if p not in results:
            t.attempts.append({"method": mode_of[t.trigger], "result": "skipped: time limit"})
            continue
        ok, note = _try_page(page_res, cover, p, results[p], t.trigger)
        t.attempts.append({"method": results[p].get("mode", mode_of[t.trigger]), "result": "used" if ok else "kept old",
                           "note": note + ((" | " + results[p].get("detect_note")) if results[p].get("detect_note") else "")})
        if ok:
            page_res[p] = results[p]
            log["pages_replaced"].append({"page": p, "trigger": t.trigger, "note": note})


def recover_counts(pdf: str, page_res: Dict[int, Dict[str, Any]], tasks: List[Task], log: Dict[str, Any]) -> None:
    """
    First page / summary page counts that could not be read: new crops and zooms, one Tesseract pass per image,
    so two agreeing reads come from two different images; then the two pages must agree with each other.
    """
    import pymupdf
    from PIL import Image

    from src.engine import ocr as O
    from src.engine.cover import agent_cover_variants, parse_cover_counts
    from src.engine.pages import deskew_gray, load_page_gray
    from src.summary_parser import SummaryPageParser

    if not any(t.trigger == "counts_unreadable" for t in tasks):
        return
    net = ("net_male", "net_female", "net_third", "net_total")
    with pymupdf.open(pdf) as doc:
        n = len(doc)
        cover_p = next((p for p in sorted(page_res) if page_res[p].get("cover")), 1)
        cover = page_res.get(cover_p, {}).get("cover")
        sum_p = next((p for p in sorted(page_res, reverse=True) if page_res[p].get("summary")), None)
        if sum_p is None:
            sum_p = next((p for p in sorted(page_res, reverse=True) if page_res[p].get("page_type") == "SUMMARY"), n)
        summary = page_res.get(sum_p, {}).get("summary")

        # summary page: 3x and gamma variants (extraction used one 2x read)
        summary_task = next((t for t in tasks if t.trigger == "counts_unreadable" and "summary" in t.detail), None)
        if summary_task is not None:
            g, _ = deskew_gray(load_page_gray(doc, sum_p - 1)[0])
            reads = []
            for name, img in (("agent_1.5x", O.upscale(g, 1.5)), ("agent_3x", O.upscale(g, 3.0)),
                              ("agent_gamma2.5x", O.gamma(O.upscale(g, 2.5), 1.6)), ("agent_2.5x", O.upscale(g, 2.5))):
                try:
                    s = SummaryPageParser().parse(Image.fromarray(img).convert("RGB")).model_dump()
                except Exception:
                    continue
                # a summary read only counts if its own table arithmetic holds
                if all(s.get(k) is not None for k in net) and _summary_consistent(s):
                    reads.append((name, s))
            vals = [tuple(s[k] for k in net) for _, s in reads]
            full = [tuple(s.get(k) for k in ("mother_total", "additions_total", "deletions_total") + net) for _, s in reads]
            cover_net = (cover["male"], cover["female"], cover["third"], cover["net_total"]) if cover and cover.get("found") else None
            accept = None
            if cover_net and any(v == cover_net for v in vals):
                accept = reads[vals.index(cover_net)][1]
                why = "summary-page variant is self-consistent and equals the first-page counts"
            elif not cover_net and len(full) >= 2 and full[0] == full[1]:
                accept = reads[0][1]
                why = "two self-consistent summary-page variants agree"
            entry = {"page": sum_p, "what": "summary net counts", "variants": {nm: [s.get(k) for k in net] for nm, s in reads},
                     "result": ("accepted: " + why) if accept else "not confirmed"}
            log["counts"].append(entry)
            if accept:
                page_res.setdefault(sum_p, {"page": sum_p, "cards": []})["summary"] = accept
                summary = accept

        # first page: new crops, one PSM per image so two votes = two images; must equal the summary page if read
        if not (cover and cover.get("found")):
            g, _ = deskew_gray(load_page_gray(doc, cover_p - 1)[0])
            res = parse_cover_counts(g, agent_cover_variants(g), psms=(6,))
            sum_net = tuple(summary.get(k) for k in net) if summary and all(summary.get(k) is not None for k in net) else None
            entry = {"page": cover_p, "what": "first-page counts", "votes": res.get("votes", {})}
            if res.get("found"):
                got = (res["male"], res["female"], res["third"], res["net_total"])
                if sum_net is None or got == sum_net:
                    res["sources"] = list(res.get("sources", [])) + (["summary page agrees"] if sum_net else [])
                    page_res.setdefault(cover_p, {"page": cover_p, "cards": []})["cover"] = res
                    entry["result"] = "accepted: two image variants agree" + (" and the summary page matches" if sum_net else "")
                else:
                    entry["result"] = f"rejected: first page {got} != summary page {sum_net}"
            else:
                entry["result"] = "not confirmed: " + res.get("note", "")
            log["counts"].append(entry)


# ------------------------------------------------------------------------------------------------------
# Field re-reading (step 4) and stamped deleted cards (step 5)
# ------------------------------------------------------------------------------------------------------

# Up to MAX_ATTEMPTS methods per cell, in this order, by what went wrong. None of them was used by the
# extraction (it read: native crop, Tesseract psm 6 x3 / whitelist / per word x3 and x4, RapidOCR line / per word
# x1.3 and x1.0, gamma 2.0 darkening, one stamp-suppression setting).
# ag_psm7 = one Tesseract call per crop in single-line mode (the extraction stacks all crops of a page into one
# psm 6 call; stacked, Tesseract read a printed "513" as "913" on every variant, alone it reads "513").
METHOD_PLANS: Dict[str, List[str]] = {
    "engines_disagree": ["ag_pad", "ag_zoom2", "ag_psm7", "ag_contrast", "ag_light"],
    "blank_or_invalid": ["ag_wide", "ag_zoom2", "ag_psm7", "ag_light", "ag_contrast"],
    "stamp_covers_text": ["ag_stamp_k13", "ag_stamp_k25", "ag_stamp_ns", "ag_stamp_angles", "ag_wide"],
    "serial_missing_or_repeated": ["ag_psm7", "ag_pad", "ag_zoom2", "ag_contrast", "ag_thin"],
    "duplicate_active_voter_id": ["ag_psm7", "ag_pad", "ag_zoom2", "ag_contrast", "ag_thin"],
}
# stamp-removal variants: oriented-opening length (px at Booth 23 scale), angle offsets, mask dilation, inpainting
STAMP_VARIANTS: Dict[str, Dict[str, Any]] = {
    "ag_stamp_k13": {"length": 13, "offsets": (-3, 0, 3), "dilate": 2, "inpaint": "telea", "radius": 2},
    "ag_stamp_k25": {"length": 25, "offsets": (-2, 0, 2), "dilate": 2, "inpaint": "telea", "radius": 2},
    "ag_stamp_ns": {"length": 17, "offsets": (-2, 0, 2), "dilate": 3, "inpaint": "ns", "radius": 3},
    "ag_stamp_angles": {"length": 15, "offsets": (-6, -3, 0, 3, 6), "dilate": 2, "inpaint": "telea", "radius": 2},
}
NAME_KINDS = ("name", "rel")
ALL_METHODS = sorted({m for plan in METHOD_PLANS.values() for m in plan}, key=len, reverse=True)


def stamp_variant(gray, name: str):
    """A DELETED-stamp removal with different settings than the extraction's (17 px, +-2 deg, 2x2, Telea r2)."""
    import cv2
    import numpy as np

    from src.engine import card_reader as CR
    from src.engine import ocr as O

    p = STAMP_VARIANTS[name]
    ang = CR.stamp_angle(gray)
    if ang is None:
        return gray
    inv = (gray < 200).astype(np.uint8) * 255
    mask = np.zeros_like(inv)
    k = max(7, O.px(p["length"])) | 1
    for off in p["offsets"]:
        for a in (ang + off, ang + 90 + off):
            mask = cv2.bitwise_or(mask, cv2.morphologyEx(inv, cv2.MORPH_OPEN, CR._line_kernel(k, a)))
    if not mask.any():
        return gray
    mask = cv2.dilate(mask, np.ones((p["dilate"], p["dilate"]), np.uint8))
    flag = cv2.INPAINT_NS if p["inpaint"] == "ns" else cv2.INPAINT_TELEA
    return cv2.inpaint(gray, mask, p["radius"], flag)


def image_variant(img, method: str):
    """Pixel-level variant of a crop; returns (image, tesseract upscale factor)."""
    import cv2
    import numpy as np

    from src.engine import ocr as O

    def zoom2(g):
        up = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        return cv2.addWeighted(up, 1.6, blur, -0.6, 0)

    if method == "ag_zoom2":
        return zoom2(img), 2.0
    if method == "ag_thin":   # 2x, then a 1 px max filter: thinner strokes separate touching letters
        return cv2.dilate(zoom2(img), np.ones((2, 2), np.uint8)), 2.0
    if method == "ag_contrast":
        lo, hi = np.percentile(img, [2, 98])
        if hi - lo < 10:
            return img, 3.0
        return np.clip((img.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8), 3.0
    if method == "ag_light":  # lighten (extraction only darkened with gamma 2.0)
        return O.gamma(img, 0.6), 3.0
    return img, 3.0


def relation_label_prefix(txt: str) -> str:
    """
    Relation label at the start of a RapidOCR line read, which usually has no colon ("FathersName:..." or
    "HusandsName..."): the letters must start with one label word within 2 edits, closer than to any other.
    """
    from src.engine import card_reader as CR

    k = CR._label_key(txt)
    scored = []
    for key in CR.REL_KEY_TO_ENUM:
        d = min(CR._lev(k[:len(v)], v) for v in CR.FUZZY_LABELS[key] if len(v) >= 8)
        scored.append((d, key))
    scored.sort()
    if scored and scored[0][0] <= 2 and (len(scored) == 1 or scored[1][0] > scored[0][0]):
        return scored[0][1]
    return ""


def gender_tail_crop(det, lines: List[Dict[str, Any]]) -> list:
    """
    The last word of the "Age ... Gender ... <value>" line, cut from the image (a stamp often hides the word
    "Gender" but not the value after it). Both engines still have to read the same gender from it.
    """
    import re

    import numpy as np

    from src.engine import ocr as O

    for ln in lines:
        if re.match(r"^\s*A[gq][eo0]\b", ln["text"], re.IGNORECASE):
            y0, y1 = max(0, int(ln["y0"]) - 2), min(det.shape[0], int(np.ceil(ln["y1"])) + 3)
            band = det[y0:y1, :]
            words = O.split_words(band)
            if len(words) >= 2:
                s, e = words[-1]
                return [band[:, max(0, s - 2):e + 3]]
    return []


def tess_single(img, scale: float = 3.0, whitelist: Optional[str] = None) -> str:
    """One Tesseract call on one crop, single-line mode (not stacked with other crops)."""
    import pytesseract
    from PIL import Image

    from src.engine import ocr as O

    cfg = "--psm 7" + (f" -c tessedit_char_whitelist={whitelist}" if whitelist else "")
    try:
        return pytesseract.image_to_string(Image.fromarray(O.pad(O.clean_bg(O.upscale(img, scale)), 12)), config=cfg).strip()
    except Exception:
        return ""


def _family(m: str) -> str:
    return "rapid" if m.startswith("rapid") else "tess"


def glyph_problem(kind: str, v: str, crops: list) -> str:
    """
    Image checks for house numbers and ages (hand check: both engines agreed on "4" for a stamped "4-23", on
    "5-78/1" for a printed "5-78/I"):
    - the crop must not show more letter-sized glyphs than the value has characters (a dropped character);
    - a house number must not end in 1 / I / l where the image shows a bare bar (they cannot be told apart).
    Returns a reason to reject, or "".
    """
    from src.engine import ocr as O

    if not crops or kind not in ("house", "age"):
        return ""
    if kind == "house":
        glyphs = sum(O.glyph_count(c) for c in crops)
        need = len([ch for ch in v if ch not in "-.,"])
        if glyphs > need:
            return f"image shows {glyphs} characters, value has {need}"
        dashes = sum(hyphen_count(c) for c in crops)
        if dashes > v.count("-"):
            return f"image shows {dashes} hyphen(s), value has {v.count('-')}"
        words = O.split_words(crops[-1])
        if words and v[-1] in "1Il":
            s, e = words[-1]
            whole, _, last_bar = O.stroke_glyph(crops[-1][:, max(0, s - 1):e + 1])
            if whole or last_bar:
                return "last character is a bare bar: I, l and 1 cannot be told apart"
        return ""
    words = O.split_words(crops[0])
    if words:
        s, e = words[0]
        glyphs = O.glyph_count(crops[0][:, max(0, s - 1):e + 1])
        if glyphs > len(v):
            return f"image shows {glyphs} digits, value has {len(v)}"
    return ""


def hyphen_count(img, thr: int = 225) -> int:
    """Short, flat, mid-height marks ('-') in a value crop (both engines dropped one: "5-2" read as "52")."""
    import cv2
    import numpy as np

    from src.engine import ocr as O

    inv = (img < thr).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(inv, connectivity=8)
    comps = [(stats[k], cents[k]) for k in range(1, n) if stats[k][4] >= 2]
    if not comps:
        return 0
    hmax = max(st[3] for st, _ in comps)
    bodies = [st for st, _ in comps if st[3] >= 0.6 * hmax]
    if not bodies:
        return 0
    top = min(st[1] for st in bodies)
    bot = max(st[1] + st[3] for st in bodies)
    band = max(1, bot - top)
    return sum(1 for st, ce in comps
               if st[3] <= 0.35 * hmax and st[2] >= 1.5 * st[3] and st[2] >= O.px(3)
               and top + 0.3 * band <= ce[1] <= top + 0.75 * band)


def decide(kind: str, new_reads: List[Tuple[str, str]], old_reads: List[Tuple[str, str]],
           old_value: str = "", old_resolved: bool = False, name_value: Optional[str] = None,
           crops: Optional[list] = None, base_crops: Optional[list] = None,
           serial_range: Optional[Tuple[int, int]] = None,
           taken_serials: Optional[set] = None) -> Tuple[Optional[str], str]:
    """
    Decision rules for one attempt:
    - Tesseract and RapidOCR must produce the same valid value from THIS attempt's crop (two reads of one
      engine are never enough); for names the letters agree across engines and spaces come from the image.
    - No other valid value may have been read by both engines earlier (that would be a real conflict).
    - A value the extraction had already confirmed (re-read because of a repeat) can only be confirmed, never replaced.
    """
    from src.engine import card_reader as CR

    def valid(x: str) -> bool:
        # a serial outside the first page's start..end range cannot be right, nor one already confirmed on another
        # card (printed serials are unique)
        if not CR.is_valid(kind, x):
            return False
        if kind == "serial" and taken_serials and x in taken_serials:
            return False
        return not (kind == "serial" and serial_range and not serial_range[0] <= int(x) <= serial_range[1])

    if kind == "serial" and (serial_range or taken_serials):
        new_reads = [(m, x if valid(x) else "") for m, x in new_reads]
    v = name_value if kind in NAME_KINDS else CR.consensus(kind, new_reads)
    if not v:
        return None, "Tesseract and RapidOCR do not agree"
    if kind == "gender":
        v = CR.gender_class(v) or v
    if not valid(v):
        return None, "agreed value fails validation"
    fams: Dict[str, set] = {}
    for m, x in old_reads:
        x2 = CR.gender_class(x) if kind == "gender" else x
        if valid(x2):
            fams.setdefault(x2, set()).add(_family(m))
    if any(x != v and len(f) >= 2 for x, f in fams.items()):
        return None, "conflicts with an earlier value read by both engines"
    if kind not in NAME_KINDS:
        counts: Dict[str, int] = {}
        for m, x in old_reads:
            x2 = CR.gender_class(x) if kind == "gender" else x
            if valid(x2) and x2 != v:
                counts[x2] = counts.get(x2, 0) + 1
        if any(n >= 2 for n in counts.values()):
            return None, "another value was read twice before"
    for cs in (crops, base_crops):
        why = glyph_problem(kind, v, cs or [])
        if why:
            return None, why
    if old_resolved and old_value and v != old_value:
        return None, f"differs from the value the extraction confirmed"
    return v, "Tesseract and RapidOCR agree"


def _name_value(cell, old_reads: Optional[List[Tuple[str, str]]] = None) -> Optional[str]:
    """
    Names are accepted by the agent under stricter rules than in extraction (hand check: the looser rules let
    through a dropped space, a dropped trailing "i" and an "l" printed where the stroke rule said "I"):
    - every valid read of THIS attempt (both engines, line and word reads) has exactly the same letters;
    - no read with those letters, earlier or now, shows a space the value does not have;
    - the image split of this attempt's crop gives the same spacing;
    - the I / l stroke rule is never used: the engines must print the same letter.
    """
    from src.engine import card_reader as CR

    cell.single_ok = False
    cell.forced = True
    if not cell.settle():
        return None
    v = cell.value
    letters = v.replace(" ", "")
    if "\x00" in v or any(ch in "|!" for ch in v):
        return None
    sp = CR._space_positions(v)
    for _, x in cell.reads:
        if x and CR.is_valid(cell.kind, x) and x.replace(" ", "") != letters:
            return None
    for m, x in list(cell.reads) + list(old_reads or []):
        if x and x.replace(" ", "").lower() == letters.lower() and x.replace(" ", "") != letters:
            return None        # a read with the same letters in another case ("MuniKannaiah" vs "Munikannaiah")
        if not x or x.replace(" ", "") != letters:
            continue
        if not set(CR._space_positions(x)) <= set(sp):
            return None
        # a Tesseract line read with the same letters must have exactly this spacing (hand check: word reads put a
        # space after a split-off dot, "Y . NAME", where every line read and the card show "Y .NAME"); RapidOCR
        # line reads are exempt because they routinely drop spaces
        if _family(m) == "tess" and "words" not in m and CR._space_positions(x) != sp:
            return None
    for fam, img_text, amb in cell.img_reads:
        if CR.merge_letters(v.replace(" ", ""), img_text.replace(" ", "").replace("|", "I")) is not None \
                and (CR._space_positions(img_text) == sp or set(CR._space_positions(img_text)) ^ set(sp) <= set(amb)):
            return v
    return None


def _save_crop(crop_dir: str, page: int, card: int, key: str, method: str, crops) -> str:
    import cv2
    import numpy as np

    from pathlib import Path

    if not crops:
        return ""
    w = max(c.shape[1] for c in crops)
    img = np.vstack([np.pad(c, ((2, 2), (0, w - c.shape[1])), constant_values=255) for c in crops])
    d = Path(crop_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"p{page:03d}_c{card:02d}_{key}_{method}.png"
    cv2.imwrite(str(p), img)
    return str(p)


def reread_page_cells(pdf: str, job: Dict[str, Any], deadline: float, crop_dir: str) -> Dict[str, Any]:
    """
    Worker side: rebuild the page exactly as extraction read it, then re-read each listed cell with up to
    MAX_ATTEMPTS new methods, both engines per attempt, stopping a cell as soon as both engines agree.
    """
    import re
    import time

    import cv2
    import numpy as np

    from src.engine import card_reader as CR
    from src.engine import ocr as O
    from src.engine.pages import deskew_gray, load_page_gray
    from src.engine.worker import _STATE, _doc, init_worker

    init_worker()
    t_start = time.perf_counter()
    reader, rapid = _STATE["reader"], _STATE["rapid"]
    page = job["page"]
    gray, _ = load_page_gray(_doc(pdf), page - 1)
    gray, _ = deskew_gray(gray, job.get("skew", 0.0) or 0.0)
    rot = job.get("rotation", 0)
    if rot:
        gray = cv2.rotate(gray, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
    from PIL import Image

    rgb = Image.fromarray(gray).convert("RGB")
    O.set_scale(job["median_w"])

    cards: Dict[int, Dict[str, Any]] = {}
    for cj in job["cards"]:
        m = re.match(r"P\d+_C\d+_R(\d+)_C(\d+)", cj["card_id"])
        meta = {"bbox": tuple(cj["bbox"]), "page_num": page, "row_idx": int(m.group(1)) if m else 0,
                "col_idx": int(m.group(2)) if m else 0, "card_id": cj["card_id"], "card_index": cj["card_index"]}
        cc = reader.card_det.crop_card(rgb, meta)
        det0 = np.array(cc.details_image.convert("L"))
        base = CR.suppress_stamp(det0) if cj["stamped"] else det0
        ser_raw = CR._strip_frame(np.array(cc.serial_image.convert("L")))
        epi_raw = CR._strip_frame(np.array(cc.epic_image.convert("L")))
        cards[cj["card_index"]] = {"job": cj, "det0": det0, "base": base, "ser_raw": ser_raw, "epi_raw": epi_raw,
                                   "ser": CR._tight(ser_raw), "epi": CR._tight(epi_raw)}
    # line geometry of the same image the extraction parsed (geometry only; these reads are not counted again)
    idxs = list(cards)
    for ci, lines in zip(idxs, O.stack_tesseract([cards[ci]["base"] for ci in idxs], scale=3.0, psm=6)):
        cards[ci]["lines"] = lines
        parsed = CR.parse_card_lines(reader.fx, lines)
        cards[ci]["fields"], cards[ci]["rel_type"] = parsed["fields"], parsed["rel_type"]

    recs = []
    for ci, cd in cards.items():
        for cell in cd["job"]["cells"]:
            used = set(cell["used_methods"])
            plan = [m for m in METHOD_PLANS[cell["trigger"]] if m not in used][:MAX_ATTEMPTS]
            recs.append({"ci": ci, "cell": cell, "plan": plan, "attempts": [], "value": None, "crop": "", "method": ""})
    rel_types: Dict[int, Dict[str, Any]] = {}

    for att in range(MAX_ATTEMPTS):
        batch = [r for r in recs if r["value"] is None and att < len(r["plan"])]
        if not batch:
            break
        if time.time() > deadline:
            for r in batch:
                r["attempts"].append({"method": r["plan"][att], "result": "not tried: agent time limit"})
            break
        # stamp variants: clean the whole card, re-parse its lines (labels hidden by the stamp may now read)
        stamp_keys = sorted({(r["ci"], r["plan"][att]) for r in batch if r["plan"][att] in STAMP_VARIANTS
                             and r["cell"]["key"] not in ("serial", "epic")})
        variant_det: Dict[Tuple[int, str], Any] = {}
        variant_parse: Dict[Tuple[int, str], Tuple[List[Dict], Dict[str, Any], str]] = {}
        if stamp_keys:
            imgs = [stamp_variant(cards[ci]["det0"], m) for ci, m in stamp_keys]
            for key, img, lines in zip(stamp_keys, imgs, O.stack_tesseract(imgs, scale=3.0, psm=6)):
                variant_det[key] = img
                p = CR.parse_card_lines(reader.fx, lines)
                variant_parse[key] = (lines, p["fields"], p["rel_type"])

        items = []   # (rec, method, kind, native crops, pixel-variant name, crops of the same place in the base image)
        for r in batch:
            m, key, cd = r["plan"][att], r["cell"]["key"], cards[r["ci"]]
            if key in ("serial", "epic"):
                raw = cd["ser_raw"] if key == "serial" else cd["epi_raw"]
                tight = cd["ser"] if key == "serial" else cd["epi"]
                crop = O.pad(raw, 4) if m == "ag_pad" else tight
                items.append((r, m, key, [crop], m, None))
                continue
            if m in STAMP_VARIANTS:
                lines, fields, rtype = variant_parse[(r["ci"], m)]
                det = variant_det[(r["ci"], m)]
                if key not in fields and key in cd["fields"]:
                    # the stamp variant keeps the card's geometry: cut its pixels at the positions parsed before
                    lines, fields = cd["lines"], cd["fields"]
                crops = reader.field_crops(det, lines, fields, key)
                # the same place in the extraction's stamp-cleaned image: a variant must not have erased text there
                base_crops = reader.field_crops(cd["base"], lines, fields, key)
                if not crops and key == "gender":
                    crops = gender_tail_crop(det, lines)
                if key == "rel" and rtype and not r["cell"].get("rel_type"):
                    rel_types.setdefault(r["ci"], {"tess": rtype, "line": lines[fields["rel"]["parts"][0][0]] if "rel" in fields else None,
                                                   "det": det, "method": m})
                items.append((r, m, key, crops, "none", base_crops))
            else:
                pad_y = O.px(3) if m == "ag_pad" else 0
                crops = reader.field_crops(cd["base"], cd["lines"], cd["fields"], key, pad_y=pad_y, wide=(m == "ag_wide"))
                if not crops and key == "gender":
                    crops = gender_tail_crop(cd["base"], cd["lines"])
                items.append((r, m, key, crops, m if m not in ("ag_pad", "ag_wide") else "none", None))

        # ---- both engines on every item of this attempt ------------------------------------------------
        name_items = [it for it in items if it[2] in NAME_KINDS and it[3]]
        other_items = [it for it in items if it[2] not in NAME_KINDS and it[3]]
        for it in items:
            if not it[3]:
                it[0]["attempts"].append({"method": it[1], "result": "no crop (label not found in this variant)"})
        fresh: Dict[int, Any] = {}
        by_var: Dict[str, List[Any]] = {}
        for it in name_items:
            c = CR.CardCell(it[2])
            c.crops = it[3]
            fresh[id(it[0])] = c
            by_var.setdefault((it[4], it[1]), []).append((it, c))
        for (var, _meth), group in by_var.items():
            cells = [c for _, c in group]
            tv = lambda imgs, _v=var: [image_variant(i, _v)[0] for i in imgs]
            tscale = image_variant(np.full((8, 8), 255, np.uint8), var)[1]
            CR.read_words(cells, lambda c: c.crops, lambda imgs: [t for t, _ in rapid.rec(tv(imgs), xstretch=1.3)],
                          "rapid", f"rapid_{group[0][0][1]}_words")
            CR.read_words(cells, lambda c: c.crops,
                          lambda imgs: [O.slot_text(ls)[0] for ls in O.stack_tesseract(tv(imgs), scale=tscale, psm=6, whitelist=CR.NAME_WL)],
                          "tess", f"tess_{group[0][0][1]}_words")
            flat = [(c, cr) for c in cells for cr in c.crops]
            rr = rapid.rec(tv([cr for _, cr in flat]), xstretch=1.3)
            if _meth == "ag_psm7":
                tt = [[{"text": tess_single(cr, tscale)}] for _, cr in flat]
            else:
                tt = O.stack_tesseract(tv([cr for _, cr in flat]), scale=tscale, psm=6)
            k = 0
            for c in cells:
                n = len(c.crops)
                c.add(f"rapid_{group[0][0][1]}", " ".join(t for t, _ in rr[k:k + n]))
                c.add(f"tess_{group[0][0][1]}", " ".join(" ".join(ln["text"] for ln in tt[k + j]) for j in range(n)))
                k += n
        wl = {"serial": CR.DIGITS, "epic": CR.EPIC_WL, "age": CR.DIGITS, "house": CR.HOUSE_WL, "gender": CR.GENDER_WL}
        xs = {"serial": 1.3, "epic": 1.3, "age": 1.6, "house": 1.6, "gender": 1.3}
        groups: Dict[Tuple[str, str], List[Any]] = {}
        for it in other_items:
            groups.setdefault((it[2], it[4]), []).append(it)
        for (kind, var), group in groups.items():
            imgs, tscale = [], 3.0
            for it in group:
                vimgs = [image_variant(cr, var)[0] for cr in it[3]]
                tscale = image_variant(it[3][0], var)[1]
                imgs.append(vimgs)
            flat = [v for vs in imgs for v in vs]
            stretch = xs[kind] if var != "ag_zoom2" else xs[kind] + 0.6
            rr = rapid.rec(flat, xstretch=stretch)
            single = var == "ag_psm7"
            if single:
                tt = [tess_single(v, 3.0, wl[kind]) for v in flat]
            else:
                tt = O.stack_tesseract(flat, scale=tscale + (1.0 if kind in ("serial", "epic") else 0.0), psm=6, whitelist=wl[kind])
            k = 0
            for it, vs in zip(group, imgs):
                n = len(vs)
                rtxt = " ".join(t for t, _ in rr[k:k + n])
                if single:
                    ttxt = " ".join(tt[k:k + n])
                elif kind in ("serial", "epic"):
                    ttxt = " ".join(O.slot_text(tt[k + j])[0] for j in range(n))
                else:
                    ttxt = " ".join(" ".join(ln["text"] for ln in tt[k + j]) for j in range(n))
                k += n
                if kind == "age":
                    rtxt, ttxt = re.sub(r"[^0-9]", "", rtxt), re.sub(r"[^0-9]", "", ttxt)
                elif kind == "house":
                    rtxt, ttxt = rtxt.replace(" ", ""), ttxt.replace(" ", "")
                fresh[id(it[0])] = [(f"rapid_{it[1]}", CR.norm_value(kind, rtxt)), (f"tess_{it[1]}", CR.norm_value(kind, ttxt))]

        # ---- decide ------------------------------------------------------------------------------------
        for it in items:
            r, m, kind, crops, _, base_crops = it
            if not crops:
                continue
            f = fresh[id(r)]
            if kind in NAME_KINDS:
                new_reads = list(f.reads)
                name_v = _name_value(f, [tuple(x) for x in r["cell"]["reads"]])
            else:
                new_reads, name_v = f, None
            old_reads = [tuple(x) for x in r["cell"]["reads"]]
            rng = job.get("serial_range")
            taken = None
            if kind == "serial":
                taken = set(job.get("taken_serials") or [])
                if r["cell"]["old_resolved"]:
                    taken.discard(r["cell"]["old_value"])   # re-reading a confirmed (repeated) serial
            v, why = decide(kind, new_reads, old_reads, r["cell"]["old_value"], r["cell"]["old_resolved"], name_v,
                            crops=crops, base_crops=base_crops, serial_range=tuple(rng) if rng else None,
                            taken_serials=taken)
            r["attempts"].append({"method": m, "reads": [list(x) for x in new_reads], "result": ("accepted" if v else "rejected") + ": " + why})
            # this attempt's reads count as earlier reads for the next attempt of the same cell
            r["cell"]["reads"] = list(r["cell"]["reads"]) + [list(x) for x in new_reads]
            if v:
                r["value"], r["method"] = v, m
                r["crop"] = _save_crop(crop_dir, page, r["ci"], kind, m, crops)
            elif att == len(r["plan"]) - 1 or att == MAX_ATTEMPTS - 1:
                r["crop"] = _save_crop(crop_dir, page, r["ci"], kind, "last", crops)

    # ---- relation label found only in a stamp variant: confirm it with RapidOCR on the same line -------
    rel_out = []
    if rel_types:
        todo = [(ci, d) for ci, d in rel_types.items() if d["line"] is not None]
        bands = []
        for ci, d in todo:
            ln, det = d["line"], d["det"]
            y0, y1 = max(0, int(ln["y0"]) - 2), min(det.shape[0], int(np.ceil(ln["y1"])) + 3)
            bands.append(det[y0:y1, :])
        for (ci, d), (txt, _) in zip(todo, rapid.rec(bands, xstretch=1.0) if bands else []):
            fz = CR._fuzzy_label(txt)
            rkey = fz[0] if fz else relation_label_prefix(txt)
            r_enum = CR.REL_KEY_TO_ENUM.get(rkey, "")
            if not r_enum:
                for rel_enum, rel_re in reader.fx._rel_patterns:
                    if rel_re.match(txt.strip()):
                        r_enum = rel_enum.value
                        break
            rel_out.append({"card_index": ci, "tess": d["tess"], "rapid": r_enum, "method": d["method"],
                            "accepted": bool(r_enum) and r_enum == d["tess"]})

    out = []
    for r in recs:
        out.append({"card_index": r["ci"], "key": r["cell"]["key"], "column": r["cell"]["column"],
                    "trigger": r["cell"]["trigger"], "old_value": r["cell"]["old_value"], "new_value": r["value"],
                    "method": r["method"], "crop": r["crop"], "attempts": r["attempts"]})
    return {"page": page, "cells": out, "relation_types": rel_out, "seconds": round(time.perf_counter() - t_start, 2)}


def recover_cells(pdf: str, page_res: Dict[int, Dict[str, Any]], tasks: List[Task], out_dir: str,
                  workers: int, deadline: float, log: Dict[str, Any]) -> None:
    """Main side: group cell tasks by page, run the pages in parallel, apply accepted values, log everything."""
    import concurrent.futures as cf
    import time
    from pathlib import Path

    from src.engine.card_reader import derive_row
    from src.engine.worker import init_worker

    cell_tasks = [t for t in tasks if t.scope == "cell" and t.column in COL_TO_CELL]
    if not cell_tasks:
        return
    by_card = {(c["page"], c["card_index"]): c for p in page_res for c in page_res[p].get("cards", [])}
    jobs: Dict[int, Dict[str, Any]] = {}
    seen = set()
    for t in cell_tasks:
        card = by_card.get((t.page, t.card_index))
        if card is None or is_human(card, t.column):
            continue
        key = COL_TO_CELL[t.column]
        if (t.page, t.card_index, key) in seen:
            continue
        seen.add((t.page, t.card_index, key))
        pr = page_res[t.page]
        job = jobs.setdefault(t.page, {"page": t.page, "skew": pr.get("skew", 0.0), "rotation": pr.get("rotation", 0),
                                       "median_w": float(sorted(c["bbox"][2] for c in pr["cards"])[len(pr["cards"]) // 2]),
                                       "cards": []})
        cj = next((x for x in job["cards"] if x["card_index"] == t.card_index), None)
        if cj is None:
            cj = {"card_index": t.card_index, "card_id": card["card_id"], "bbox": card["bbox"],
                  "stamped": card["values"]["Status"] == "Deleted" or card.get("stamp_score", 0) >= 250, "cells": []}
            job["cards"].append(cj)
        cell = card["cells"][key]
        cj["cells"].append({"key": key, "column": t.column, "trigger": t.trigger, "old_value": cell["value"],
                            "old_resolved": bool(cell["resolved"]), "reads": cell["reads"],
                            # methods already tried on this cell (read tags carry the method name, see run_log.json)
                            "used_methods": sorted({am for am in ALL_METHODS for m, _ in cell["reads"] if am in m}),
                            "rel_type": card.get("relation_type", "")})
    if not jobs:
        return
    cover = next((r["cover"] for _, r in sorted(page_res.items()) if (r.get("cover") or {}).get("found")), None)
    from collections import Counter

    confirmed = Counter(c["values"]["Serial No"] for p in page_res for c in page_res[p].get("cards", [])
                        if c["cells"]["serial"]["resolved"])
    taken = sorted(s for s, n in confirmed.items() if n == 1)   # a repeated serial is itself in doubt
    for job in jobs.values():
        job["serial_range"] = [cover["start_serial"], cover["end_serial"]] if cover else None
        job["taken_serials"] = taken
    crop_dir = str(Path(out_dir) / "agent_crops")
    results = []
    n = min(max(1, workers), len(jobs))
    # biggest pages first so the pool finishes together
    order = sorted(jobs.values(), key=lambda j: -sum(len(c["cells"]) for c in j["cards"]))
    if n == 1:
        init_worker()
        results = [reread_page_cells(pdf, j, deadline, crop_dir) for j in order]
    else:
        with cf.ProcessPoolExecutor(max_workers=n, initializer=init_worker) as ex:
            futs = [ex.submit(reread_page_cells, pdf, j, deadline, crop_dir) for j in order]
            for fut in cf.as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as err:
                    log.setdefault("errors", []).append(f"{type(err).__name__}: {err}"[:300])

    task_of = {(t.page, t.card_index, COL_TO_CELL[t.column]): t for t in cell_tasks}
    touched = set()
    for res in results:
        p = res["page"]
        for rt in res["relation_types"]:
            card = by_card[(p, rt["card_index"])]
            log["relation_types"].append({"page": p, **rt})
            if rt["accepted"] and not card.get("relation_type"):
                card["relation_type"] = rt["tess"]
                touched.add((p, rt["card_index"]))
        for c in res["cells"]:
            card = by_card[(p, c["card_index"])]
            cell = card["cells"][c["key"]]
            for a in c["attempts"]:
                cell["reads"].extend([tuple(x) for x in a.get("reads", [])])
            t = task_of.get((p, c["card_index"], c["key"]))
            if t is not None:
                t.attempts = c["attempts"]
            entry = {"page": p, "card_index": c["card_index"], "card_id": card["card_id"],
                     "serial": card["values"]["Serial No"], "column": c["column"], "trigger": c["trigger"],
                     "old_value": c["old_value"], "new_value": c["new_value"], "method": c["method"],
                     "crop": c["crop"], "attempts": len(c["attempts"])}
            veto = ""
            if c["new_value"] is not None and not cell["resolved"]:
                from src.engine import fieldnet as FN

                # the trained field reader can block the agent's value too (it never sets one)
                veto = FN.veto_reason(c["key"], {**cell, "value": c["new_value"], "resolved": True, "how": "agent"})
            if veto:
                cell["reason"] = veto
                entry["note"] = veto
                entry["readings"] = [r for a in c["attempts"] for r in a.get("reads", [])]
                log["unresolved"].append(entry)
            elif c["new_value"] is not None and not cell["resolved"]:
                cell.update(value=c["new_value"], resolved=True, reason="",
                            how=f"agent: {c['method']} (Tesseract and RapidOCR agree)")
                touched.add((p, c["card_index"]))
                log["updates"].append(entry)
            elif c["new_value"] is not None:
                entry["note"] = "confirmed the extraction's value"
                log["confirmed"].append(entry)
            else:
                entry["readings"] = [r for a in c["attempts"] for r in a.get("reads", [])]
                log["unresolved"].append(entry)
    for key in touched:
        derive_row(by_card[key])
    log["cell_pages"] = len(jobs)
    log["cell_seconds_by_page"] = {r["page"]: r["seconds"] for r in results}


def save_layout_samples(pdf: str, out_dir: str, max_pages: int = 4) -> List[str]:
    """Unknown layout: save small page images so a person can look before anything is extracted."""
    from pathlib import Path

    import pymupdf

    d = Path(out_dir) / "samples"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    with pymupdf.open(pdf) as doc:
        for i in range(min(max_pages, len(doc))):
            pix = doc[i].get_pixmap(dpi=60)
            p = d / f"page_{i + 1:02d}.png"
            pix.save(str(p))
            paths.append(str(p))
    return paths


def run_agent(pdf: str, page_res: Dict[int, Dict[str, Any]], cards: List[Dict[str, Any]],
              cover: Optional[Dict[str, Any]], summary: Optional[Dict[str, Any]], rec: Dict[str, Any],
              out_dir: str, workers: int, time_limit: Optional[float] = None,
              approve_layout: bool = False) -> Dict[str, Any]:
    """
    Run the agent over everything the extraction left unresolved. Returns the agent log; page_res and the
    cards inside it are updated in place (the caller re-assembles and re-reconciles).
    """
    import time
    from pathlib import Path

    from src.engine.reconcile import reconcile

    t0 = time.perf_counter()
    limit = time_limit_s(time_limit)
    deadline = time.time() + limit
    tasks = build_work_list(page_res, cards, cover, summary, rec)
    if approve_layout:
        tasks = [t for t in tasks if t.trigger != "unknown_layout"]
    log: Dict[str, Any] = {
        "time_limit_s": limit,
        "work_list_summary": summarize(tasks),
        "work_list": [],
        "counts": [],
        "pages_replaced": [],
        "updates": [],
        "confirmed": [],
        "unresolved": [],
        "relation_types": [],
        "stopped": "",
    }
    crops_dir = str(Path(out_dir) / "crops")
    if tasks and tasks[0].trigger == "unknown_layout":
        log["stopped"] = "unknown_layout"
        log["samples"] = save_layout_samples(pdf, out_dir)
    else:
        recover_counts(pdf, page_res, tasks, log)
        recover_pages(pdf, page_res, cover, tasks, crops_dir, workers, deadline, log)
        if log["pages_replaced"]:
            # cards changed: rebuild the cell-level part of the work list from the new pages
            new_cards = page_cards(page_res)
            cover_now = next((r["cover"] for p, r in sorted(page_res.items()) if r.get("cover", {}).get("found")), cover)
            rec = reconcile(new_cards, cover_now, summary)
            tasks = [t for t in tasks if t.scope != "cell"] + \
                [t for t in build_work_list(page_res, new_cards, cover_now, summary, rec) if t.scope == "cell"]
        if time.time() < deadline:
            recover_cells(pdf, page_res, tasks, out_dir, workers, deadline, log)
    if time.time() > deadline:
        log["stopped"] = log["stopped"] or "time_limit"
    log["work_list"] = [t.to_dict() for t in tasks]
    log["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return log


def summarize(tasks: List[Task]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for t in tasks:
        out[t.trigger] = out.get(t.trigger, 0) + 1
    return out


def deleted_readded_suggestions(cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    A Voter ID that is confirmed on a Deleted row and on an Active row may be a voter who was deleted and added
    again. Shown as a suggestion in the Check sheet only; nothing is copied between the rows.
    """
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for c in cards:
        if c["cells"]["epic"]["resolved"] and c["values"]["Voter ID"]:
            by_id.setdefault(c["values"]["Voter ID"], []).append(c)
    out = []
    for vid, cs in by_id.items():
        dels = [c for c in cs if c["values"]["Status"] == "Deleted"]
        acts = [c for c in cs if c["values"]["Status"] == "Active"]
        for d in dels:
            for a in acts:
                out.append({"voter_id": vid, "deleted_serial": d["values"]["Serial No"], "active_serial": a["values"]["Serial No"],
                            "note": "Same Voter ID on a Deleted and an Active row: possibly deleted and re-added. "
                                    "Suggestion only; no values were copied."})
    return out
