"""Many PDFs at once: first-in first-out queue, no size limit, ZIP download, resume after restart (synthetic data)."""

import io
import json
import threading
import time
import zipfile
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

import server
from tests.test_server import _pdf


@pytest.fixture
def dirs(tmp_path):
    with mock.patch.object(server, "JOBS_DIR", tmp_path / "jobs"), mock.patch.object(server, "UPLOADS_DIR", tmp_path / "uploads"), \
            mock.patch.dict(server.jobs_db, clear=True):
        yield tmp_path


def _fake_engine(order, active, peak):
    def run(pdf_path, out_dir, progress=None, **kw):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        order.append(Path(pdf_path).name)
        time.sleep(0.02)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        xlsx = out / (Path(pdf_path).stem + "_voters.xlsx")
        xlsx.write_bytes(b"PK\x03\x04synthetic")
        active[0] -= 1
        return {"verdict": "VERIFIED", "rows": 1, "active": 1, "deleted": 0, "active_male": 1, "active_female": 0,
                "active_third": 0, "father_cards": 1, "blank_father_on_father_cards": 0, "yellow_cells": 0,
                "unreadable_rows": 0, "missing_serials": [], "repeated_serials": [], "duplicate_epics_active": [],
                "timings_s": {"total": 0.02}, "cover": None, "checks": [], "output_file": str(xlsx), "cards": []}
    return run


def _wait_done(c, ids, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if all(c.get(f"/api/status/{j}").json()["status"] == "completed" for j in ids):
            return True
        time.sleep(0.05)
    return False


def test_twelve_pdfs_run_one_at_a_time_in_upload_order_and_zip(dirs):
    order, active, peak = [], [0], [0]
    c = TestClient(server.app)
    gate = threading.Event()
    real = _fake_engine(order, active, peak)

    def engine(*a, **kw):
        gate.wait(5)                                   # hold the first run until all 12 are uploaded
        return real(*a, **kw)

    with mock.patch.object(server, "run_single_pdf", side_effect=engine):
        ids = []
        for i in range(12):
            r = c.post("/api/convert", files={"file": (f"Roll {i:02d}.pdf", _pdf(), "application/pdf")})
            assert r.status_code == 200
            ids.append(r.json()["job_id"])
        assert [j["position"] for j in c.get("/api/jobs").json()["jobs"] if j["status"] == "queued"]
        gate.set()
        assert _wait_done(c, ids)
    assert order == [f"Roll {i:02d}.pdf" for i in range(12)]          # first in, first out
    assert peak[0] == 1                                                 # never two runs at once
    z = c.get("/api/download-zip", params={"ids": ",".join(ids + ["nothere1"])})
    assert z.status_code == 200 and z.headers["x-workbooks"] == "12"
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert sorted(names) == [f"Roll {i:02d}_voters.xlsx" for i in range(12)]
    assert c.get("/api/download-zip", params={"ids": "nothere1"}).status_code == 404


def test_no_size_or_page_limit_by_default(dirs):
    assert server.MAX_PDF_BYTES == 0 and server.MAX_PAGES == 0
    h = TestClient(server.app).get("/api/health").json()
    assert h["max_upload_mb"] == 0 and h["max_pages"] == 0
    with mock.patch.object(server, "run_single_pdf", side_effect=_fake_engine([], [0], [0])):
        c = TestClient(server.app)
        r = c.post("/api/convert", files={"file": ("big.pdf", _pdf(400), "application/pdf")})
        assert r.status_code == 200                                    # 400 pages accepted
        assert _wait_done(c, [r.json()["job_id"]])


def test_deleted_job_never_blocks_the_queue(dirs):
    server._enqueue("gone0002")                       # no such job any more
    end = time.time() + 5
    while "gone0002" in server._queue_order and time.time() < end:
        time.sleep(0.02)
    assert "gone0002" not in server._queue_order


def test_queue_resumes_after_restart(dirs):
    up = dirs / "uploads" / "wait0001"
    up.mkdir(parents=True)
    (up / "w.pdf").write_bytes(_pdf())
    out = dirs / "jobs" / "wait0001"
    out.mkdir(parents=True)
    (out / "job.json").write_text(json.dumps({"job_id": "wait0001", "filename": "w.pdf", "status": "queued", "created": 1,
                                              "pdf_path": str(up / "w.pdf"), "output_dir": str(out)}), encoding="utf-8")
    order = []
    with mock.patch.object(server, "run_single_pdf", side_effect=_fake_engine(order, [0], [0])):
        server._resume_queue()
        c = TestClient(server.app)
        assert _wait_done(c, ["wait0001"])
    assert order == ["w.pdf"]


def test_a_pdf_read_in_the_server_process_is_closed_again(tmp_path):
    """One-page PDFs (and single-page rescans) are read in this process; the file must not stay open."""
    import os

    from src.engine.run import _run_pages
    from src.engine.worker import _STATE

    p = tmp_path / "one.pdf"
    p.write_bytes(_pdf())
    _run_pages(str(p), [1], None, "normal", 8, lambda r: None)
    assert str(p) not in _STATE.get("docs", {})
    os.remove(p)                                          # Windows refuses this while a handle is open
