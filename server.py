"""FastAPI server: one upload, one automatic run, one Excel download (`<pdf_name>_voters.xlsx`).

Extraction, rescan, the re-verification agent, count reconciliation and the reverse check of the written
workbook all run inside `src.engine.run.run_single_pdf`; logs stay on disk as JSON (`run_log.json`).

Every job lives in its own folder `jobs_output/<job_id>/` (`job.json`, `run_log.json`, `human_edits.json`, the
workbook, crops), so a job survives a server restart and a page reload. Any cell of any row can be fixed by a
person (POST /api/edit/{job_id}); the edit is saved to `human_edits.json` first and the same workbook is rewritten.
"""

import json
import os
from collections import deque
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.engine.human import JobNotFound, apply_edits, atomic_write_text, load_log, rewrite_workbook
from src.engine.reconcile import COLUMNS
from src.engine.run import run_single_pdf
from src.review.router import router as review_v2_router
from src.security import configure_secure_logging

configure_secure_logging()

app = FastAPI(title="Electoral Roll PDF to Excel", version="3.3.0")
app.include_router(review_v2_router)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
JOBS_DIR = BASE_DIR / "jobs_output"
for _d in (STATIC_DIR, UPLOADS_DIR, JOBS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
# No size or page limit by default (owner's choice). Set PDF2XL_MAX_MB / PDF2XL_MAX_PAGES to impose one.
MAX_PDF_BYTES = int(float(os.getenv("PDF2XL_MAX_MB", "0")) * 1024 * 1024)
MAX_PAGES = int(os.getenv("PDF2XL_MAX_PAGES", "0"))
NO_CACHE = {"Cache-Control": "no-store, max-age=0"}
JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
JOB_KEYS = ("job_id", "filename", "status", "error", "pdf_path", "output_dir", "output_file", "samples", "created")
jobs_db: Dict[str, Dict[str, Any]] = {}
_run_lock = threading.Lock()  # one run at a time: each run already uses every worker process
# first in, first out: many PDFs can be uploaded at once; they are converted one after another in upload order
_queue_order: "deque[str]" = deque()
_queue_cv = threading.Condition()


def _enqueue(job_id: str, approve_layout: bool = False) -> None:
    with _queue_cv:
        _queue_order.append(job_id)
    threading.Thread(target=_run_job, args=(job_id, approve_layout), daemon=True).start()


def _queue_position(job_id: str) -> Optional[int]:
    with _queue_cv:
        return (list(_queue_order).index(job_id) + 1) if job_id in _queue_order else None


RESULT_KEYS = ("verdict", "rows", "active", "deleted", "active_male", "active_female", "active_third",
               "father_cards", "blank_father_on_father_cards", "yellow_cells", "unreadable_rows",
               "missing_serials", "repeated_serials", "duplicate_epics_active", "timings_s", "cover", "agent",
               "workbook_stale")


@app.exception_handler(Exception)
async def _json_errors(request: Request, exc: Exception):
    """Never answer with a bare 'Internal Server Error': the UI shows this message to the person."""
    traceback.print_exc()
    return JSONResponse({"ok": False, "detail": f"Server error: {type(exc).__name__}: {exc}"}, status_code=500)


def _result_from(res: Dict[str, Any]) -> Dict[str, Any]:
    """UI view of a run (or of the run log after human edits)."""
    cards = res["cards"]
    out = {k: res.get(k) for k in RESULT_KEYS}
    out["timings_s"] = out["timings_s"] or {}
    out["checks"] = res.get("checks") or []
    out["output_name"] = Path(res["output_file"]).name
    out["human_edits"] = sum(len(c.get("human_edits") or {}) for c in cards)
    out["deleted_red_cells"] = sum(len(c.get("deleted_unread") or {}) for c in cards)
    out["unresolved"] = [
        {"row": i + 2, "page": c["page"], "card": c["card_index"], "serial": c["values"]["Serial No"],
         "status": c["values"]["Status"], "column": col, "value": c["values"].get(col, ""), "reason": why}
        for i, c in enumerate(cards) for col, why in c["unresolved"].items()
    ]
    return out


# ---- job storage: jobs_output/<job_id>/job.json ----------------------------------------------------------------

def _save_job(job: Dict[str, Any]) -> None:
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "job.json", json.dumps({k: job.get(k) for k in JOB_KEYS}, indent=1))


def _crops_from(cards) -> Dict[str, Optional[str]]:
    return {f"{c['page']}_{c['card_index']}": c.get("crop_path") for c in cards}


def _load_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Rebuild a job from its folder (after a restart)."""
    out = JOBS_DIR / job_id
    meta_p, log_p = out / "job.json", out / "run_log.json"
    if not meta_p.exists() and not log_p.exists():
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    job = {"job_id": job_id, "filename": meta.get("filename", ""), "status": meta.get("status", ""),
           "error": meta.get("error"), "pdf_path": meta.get("pdf_path", ""), "output_dir": str(out),
           "output_file": meta.get("output_file"), "samples": meta.get("samples") or [], "created": meta.get("created"),
           "progress": {}, "result": None}
    if log_p.exists() and job["status"] in ("", "completed"):
        log = load_log(out)
        if log.get("cards") is not None and log.get("output_file"):
            job.update(status="completed", output_file=log["output_file"], result=_result_from(log),
                       crops=_crops_from(log["cards"]), filename=job["filename"] or log.get("pdf", ""))
            job["progress"] = {"stage": "DONE", "percentage": 100.0,
                               "message": f"{log['verdict']}: {log['rows']} rows, {log['yellow_cells']} yellow cells"}
    if job["status"] == "completed" and job["result"] is None:
        job.update(status="failed", error="The results of this job are missing (no run_log.json). Upload the PDF again.")
    if job["status"] in ("queued", "processing"):
        job.update(status="failed", error="The server restarted during this conversion. Upload the PDF again.")
    if job["status"] == "failed":
        job["progress"] = {"stage": "FAILED", "percentage": 0.0, "message": f"Failed: {job['error']}"}
    return job


def _get_job(job_id: str) -> Dict[str, Any]:
    if not JOB_ID.match(job_id or ""):
        raise HTTPException(status_code=404, detail="Job ID not found.")
    job = jobs_db.get(job_id)
    if job is None:
        job = _load_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job ID not found.")
        jobs_db[job_id] = job
    return job


def _completed_job(job_id: str) -> Dict[str, Any]:
    job = _get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job is not completed yet.")
    return job


def _refresh(job: Dict[str, Any], log: Dict[str, Any]) -> None:
    job["result"] = _result_from(log)
    job["progress"] = {"stage": "DONE", "percentage": 100.0,
                       "message": f"{log['verdict']}: {log['rows']} rows, {log['yellow_cells']} yellow cells"}


def _run_job(job_id: str, approve_layout: bool = False):
    job = jobs_db.get(job_id)
    if job is None:                           # deleted before its turn: give up the place in the queue
        with _queue_cv:
            if job_id in _queue_order:
                _queue_order.remove(job_id)
            _queue_cv.notify_all()
        return

    def progress(stage: str, pct: float, msg: str):
        job["progress"] = {"stage": stage, "percentage": round(float(pct), 1), "message": msg}

    try:
        with _queue_cv:                       # wait for the jobs uploaded before this one
            while job_id in _queue_order and _queue_order[0] != job_id:
                _queue_cv.wait()
        with _run_lock:
            job["status"] = "processing"
            job["started"] = time.time()
            _save_job(job)
            res = run_single_pdf(job["pdf_path"], job["output_dir"], progress=progress, approve_layout=approve_layout)
        if str(res.get("verdict", "")).startswith("STOPPED"):
            # unknown layout: nothing exported until a person approves the sample pages
            job["samples"] = res.get("samples", [])
            job["result"] = {"verdict": res["verdict"], "samples": len(job["samples"])}
            job["status"] = "needs_approval"
            job["progress"] = {"stage": "STOPPED", "percentage": 100.0, "message": res["verdict"]}
            _save_job(job)
            return
        cards = res["cards"]
        job["result"] = _result_from(res)
        job["output_file"] = res["output_file"]
        job["crops"] = _crops_from(cards)
        job["status"] = "completed"
        job["progress"] = {"stage": "DONE", "percentage": 100.0,
                           "message": f"{res['verdict']}: {res['rows']} rows, {res['yellow_cells']} yellow cells"}
        _save_job(job)
    except Exception as exc:  # surface the failure to the UI; the traceback goes to the server log
        traceback.print_exc()
        job["status"] = "failed"
        job["error"] = str(exc)
        job["progress"] = {"stage": "FAILED", "percentage": job["progress"].get("percentage", 0), "message": f"Failed: {exc}"}
        try:
            _save_job(job)
        except OSError:
            pass
    finally:
        with _queue_cv:
            if job_id in _queue_order:
                _queue_order.remove(job_id)
            _queue_cv.notify_all()


@app.on_event("startup")
def _resume_queue():
    """Jobs that were waiting or running when the server stopped are queued again, in their upload order."""
    waiting = []
    for p in JOBS_DIR.glob("*/job.json"):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("status") in ("queued", "processing") and Path(m.get("pdf_path") or "").exists() and JOB_ID.match(p.parent.name):
            waiting.append(m)
    for m in sorted(waiting, key=lambda m: m.get("created") or 0):
        jid = m["job_id"]
        jobs_db[jid] = {**{k: m.get(k) for k in JOB_KEYS}, "status": "queued", "result": None, "error": None,
                        "output_dir": str(JOBS_DIR / jid),
                        "progress": {"stage": "QUEUED", "percentage": 0.0, "message": "Queued again after a server restart"}}
        _save_job(jobs_db[jid])
        _enqueue(jid)


@app.post("/api/convert")
async def start_conversion(file: UploadFile = File(...)):
    """Upload one Electoral Roll PDF; extraction, re-checks and verification run automatically."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    job_id = uuid.uuid4().hex[:8]
    up = UPLOADS_DIR / job_id
    up.mkdir(parents=True, exist_ok=True)
    pdf_path = up / Path(file.filename).name
    size = 0
    try:
        with open(pdf_path, "wb") as f:               # streamed to disk: no size limit, no whole file in memory
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if MAX_PDF_BYTES and size > MAX_PDF_BYTES:
                    raise HTTPException(status_code=413, detail=f"The PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MiB (PDF2XL_MAX_MB).")
                f.write(chunk)
        _check_pdf(pdf_path)
    except HTTPException:
        shutil.rmtree(up, ignore_errors=True)
        raise
    jobs_db[job_id] = {
        "job_id": job_id, "filename": Path(file.filename).name, "status": "queued",
        "progress": {"stage": "QUEUED", "percentage": 0.0, "message": "Queued"}, "created": time.time(),
        "result": None, "error": None, "pdf_path": str(pdf_path), "output_dir": str(JOBS_DIR / job_id),
    }
    _save_job(jobs_db[job_id])
    _enqueue(job_id)
    return JSONResponse({"job_id": job_id, "filename": jobs_db[job_id]["filename"], "status": "queued",
                         "position": _queue_position(job_id)})


def _check_pdf(path: Path) -> int:
    """Reject what the engine cannot read before a job is queued. Returns the page count."""
    with open(path, "rb") as f:
        head = f.read(1024)
    if b"%PDF" not in head:
        raise HTTPException(status_code=400, detail="This file is not a PDF (no %PDF marker at the start).")
    import pymupdf

    try:
        with pymupdf.open(str(path)) as doc:
            if doc.needs_pass:
                raise HTTPException(status_code=422, detail="The PDF is password protected. Unlock it first.")
            pages = len(doc)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"The PDF cannot be opened: {exc}")
    if pages < 1 or (MAX_PAGES and pages > MAX_PAGES):
        raise HTTPException(status_code=422, detail=f"The PDF has {pages} pages; 1 to {MAX_PAGES or 'any number of'} are supported.")
    return pages


@app.get("/api/health")
def health():
    """Smoke test without personal data: versions and whether both OCR engines are installed."""
    info: Dict[str, Any] = {"ok": True, "version": app.version, "max_upload_mb": MAX_PDF_BYTES // (1024 * 1024),
                            "max_pages": MAX_PAGES, "queue": len(_queue_order)}
    try:
        import pytesseract

        from src.config import TESSERACT_CMD
        if TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        info["tesseract"] = str(pytesseract.get_tesseract_version())
    except Exception as exc:
        info.update(ok=False, tesseract=f"not available: {exc}")
    try:
        import rapidocr_onnxruntime  # noqa: F401

        info["rapidocr"] = "installed"
    except Exception as exc:
        info.update(ok=False, rapidocr=f"not available: {exc}")
    from src.engine.run import default_workers

    info["workers"] = default_workers()
    return JSONResponse(info, status_code=200 if info["ok"] else 503)


@app.delete("/api/job/{job_id}")
def delete_job(job_id: str):
    """Remove a job and every file it made (uploaded PDF, workbook, crops, logs, human edits). Cannot be undone."""
    job = _get_job(job_id)
    if job["status"] in ("queued", "processing"):
        raise HTTPException(status_code=409, detail="The job is still running; delete it when it has finished.")
    for d in (JOBS_DIR / job_id, UPLOADS_DIR / job_id):
        if d.exists():
            try:
                shutil.rmtree(d)
            except PermissionError as exc:
                raise HTTPException(status_code=409, detail=f"A file of this job is open in another program "
                                                            f"(close it, e.g. the workbook in Excel, and delete again): {Path(exc.filename or '').name}")
    jobs_db.pop(job_id, None)
    return JSONResponse({"ok": True, "deleted": job_id})


@app.get("/api/status/{job_id}")
def get_job_status(job_id: str):
    job = _get_job(job_id)
    return JSONResponse({k: job.get(k) for k in ("job_id", "filename", "status", "progress", "result", "error")},
                        headers=NO_CACHE)


@app.get("/api/jobs")
def list_jobs(limit: int = 100):
    for p in JOBS_DIR.glob("*/job.json"):          # jobs from before a restart
        if p.parent.name not in jobs_db and JOB_ID.match(p.parent.name):
            try:
                _get_job(p.parent.name)
            except Exception:
                continue
    items = sorted(jobs_db.values(), key=lambda j: -(j.get("created") or 0))[:max(1, min(limit, 500))]
    return JSONResponse({"jobs": [{"job_id": j["job_id"], "filename": j["filename"], "status": j["status"],
                                   "created": j.get("created"), "position": _queue_position(j["job_id"]),
                                   "progress": (j.get("progress") or {}).get("percentage"),
                                   "verdict": (j.get("result") or {}).get("verdict"),
                                   "rows": (j.get("result") or {}).get("rows"),
                                   "yellow_cells": (j.get("result") or {}).get("yellow_cells"),
                                   "human_edits": (j.get("result") or {}).get("human_edits")} for j in items]})


@app.get("/api/download-zip")
def download_zip(ids: str = ""):
    """Several finished workbooks in one ZIP: ids=<job_id>,<job_id>,... (jobs not finished are left out)."""
    import io
    import zipfile

    buf, names, n = io.BytesIO(), set(), 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for jid in [x.strip() for x in ids.split(",") if x.strip()]:
            try:
                job = _completed_job(jid)
            except HTTPException:
                continue
            try:
                log = load_log(job["output_dir"])
                if log.get("workbook_stale"):
                    rewrite_workbook(job["output_dir"], log)
            except JobNotFound:
                pass
            path = Path(job["output_file"] or "")
            if not path.exists():
                continue
            name = path.name
            while name in names:
                name = f"{Path(name).stem}_{jid}.xlsx"
            names.add(name)
            z.write(path, name)
            n += 1
    if not n:
        raise HTTPException(status_code=404, detail="None of the selected jobs has a finished workbook yet.")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={**NO_CACHE, "Content-Disposition": 'attachment; filename="voters_workbooks.zip"', "X-Workbooks": str(n)})


@app.get("/api/download/{job_id}")
def download(job_id: str):
    """The one deliverable: `<pdf_name>_voters.xlsx` (sheets "Voters" and "Check"), always the latest version."""
    job = _completed_job(job_id)
    try:
        log = load_log(job["output_dir"])
    except JobNotFound:
        log = {}
    if log.get("workbook_stale"):
        # an earlier save could not replace the workbook (it was open in Excel): write it now
        res = rewrite_workbook(job["output_dir"], log)
        _refresh(job, res["log"])
        if not res["workbook_written"]:
            return JSONResponse({"ok": False, "detail": res["message"]}, status_code=409)
    path = Path(job["output_file"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Workbook not found.")
    r = job.get("result") or {}
    counts = {"X-Verdict": r.get("verdict"), "X-Rows": r.get("rows"), "X-Active": r.get("active"),
              "X-Deleted": r.get("deleted"), "X-Yellow-Cells": r.get("yellow_cells"), "X-Human-Edits": r.get("human_edits")}
    headers = {**NO_CACHE, **{k: str(v) for k, v in counts.items() if v is not None}}
    return FileResponse(path, filename=path.name, media_type=XLSX_MIME, headers=headers)


def _edit_response(job: Dict[str, Any], res: Dict[str, Any]) -> JSONResponse:
    _refresh(job, res["log"])
    body = {"ok": True, "saved": True, "workbook_written": res["workbook_written"], "message": res["message"],
            "applied": res.get("applied", []), "result": job["result"]}
    return JSONResponse(body)


@app.post("/api/edit/{job_id}")
def edit_cells(job_id: str, payload: Dict[str, Any] = Body(...)):
    """
    Human fix of any cell of any row: {"edits": [{"page", "card", "column", "value", "mark"?}]}, rows addressed by
    page and card index. mark: "value" (default), "blank" (the card prints nothing) or "unreadable" (stays yellow).
    Edits are validated (all or nothing), saved to human_edits.json, reconciliation runs again and the same
    workbook is rewritten and re-verified. 200 {saved, workbook_written, message, result}; 422 {errors}.
    If the workbook is open in Excel the edit is still saved and workbook_written is false (retry: /api/rewrite).
    """
    job = _completed_job(job_id)
    edits = payload.get("edits") if isinstance(payload, dict) else None
    if not edits or not isinstance(edits, list) or not all(
            isinstance(e, dict) and {"page", "card", "column"} <= set(e) and ("value" in e or e.get("mark")) for e in edits):
        raise HTTPException(status_code=400, detail="Send edits as [{page, card, column, value, mark?}].")
    bad_cols = sorted({str(e["column"]) for e in edits if e["column"] not in COLUMNS})
    if bad_cols:
        raise HTTPException(status_code=400, detail=f"Unknown column(s): {', '.join(bad_cols)}")
    try:
        res = apply_edits(job["output_dir"], edits, who="web")
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not res["ok"]:
        return JSONResponse({"ok": False, "errors": res["errors"]}, status_code=422)
    return _edit_response(job, res)


@app.post("/api/rewrite/{job_id}")
def rewrite(job_id: str):
    """Retry writing the workbook after it was locked (close it in Excel first). Saved edits are kept."""
    job = _completed_job(job_id)
    return _edit_response(job, rewrite_workbook(job["output_dir"]))


@app.get("/api/rows/{job_id}")
def find_rows(job_id: str, q: str = "", limit: int = 20):
    """
    Find rows to edit (any row, yellow or not): q = a serial number, "page/card" (e.g. 3/1), a Voter ID or part
    of a name. Returns the 9 workbook values, the yellow columns and the human-edited columns of each match.
    """
    job = _completed_job(job_id)
    cards = load_log(job["output_dir"])["cards"]
    q = (q or "").strip()
    m = re.fullmatch(r"(\d+)\s*[/ ,]\s*(\d+)", q)
    found = []
    for i, c in enumerate(cards):
        v = c["values"]
        if m:
            hit = c["page"] == int(m.group(1)) and c["card_index"] == int(m.group(2))
        elif q.isdigit():
            hit = v["Serial No"] == q
        else:
            ql = q.lower()
            hit = bool(ql) and (ql in v["Voter ID"].lower() or ql in v["Name"].lower())
        if hit:
            found.append({"row": i + 2, "page": c["page"], "card": c["card_index"], "values": v,
                          "relation_type": c.get("relation_type", ""), "yellow": c["unresolved"],
                          "red": c.get("deleted_unread") or {},
                          "human_edited": sorted((c.get("human_edits") or {}).keys())})
            if len(found) >= max(1, min(limit, 100)):
                break
    return JSONResponse({"rows": found, "columns": COLUMNS})


@app.get("/api/sample/{job_id}/{n}")
def layout_sample(job_id: str, n: int):
    """Sample page image shown when a file stopped on an unknown layout."""
    job = _get_job(job_id)
    samples = job.get("samples") or []
    if not 0 <= n < len(samples) or not Path(samples[n]).exists():
        raise HTTPException(status_code=404, detail="Sample not found.")
    return FileResponse(samples[n], media_type="image/png")


@app.post("/api/approve/{job_id}")
def approve_layout(job_id: str):
    """A person looked at the sample pages and approves extraction of this unknown layout."""
    job = _get_job(job_id)
    if job["status"] != "needs_approval":
        raise HTTPException(status_code=400, detail="This job is not waiting for layout approval.")
    job["status"] = "queued"
    job["progress"] = {"stage": "QUEUED", "percentage": 0.0, "message": "Approved; extracting"}
    _save_job(job)
    _enqueue(job_id, True)
    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.get("/api/card-image/{job_id}/{page}/{card}")
def card_image(job_id: str, page: int, card: int):
    """Card crop for checking a cell against the original."""
    job = _get_job(job_id)
    p = (job.get("crops") or {}).get(f"{page}_{card}")
    if not p or not Path(p).exists():
        raise HTTPException(status_code=404, detail="Card image not found.")
    return FileResponse(p, media_type="image/png")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>Electoral Roll PDF to Excel</h1>"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
