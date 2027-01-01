"""Saving human edits through the web API (synthetic data only): save -> download, restart, locks, bad ids."""

import io
import json
import sys
from unittest import mock

import openpyxl
import pytest
from fastapi.testclient import TestClient

import server
from src.engine import human as H
from tests.test_human_edit import _job, _yellow_name_cards, excel_style_lock


@pytest.fixture
def job(tmp_path):
    """A finished job folder jobs_output/<id>/ with job.json, run_log.json and the workbook (as after a run)."""
    jid = "a1b2c3d4"
    out = tmp_path / jid
    out.mkdir()
    xlsx = _job(out, _yellow_name_cards())
    H.rewrite_workbook(out)
    (out / "job.json").write_text(json.dumps({"job_id": jid, "filename": "t.pdf", "status": "completed",
                                              "output_dir": str(out), "output_file": str(xlsx)}), encoding="utf-8")
    with mock.patch.object(server, "JOBS_DIR", tmp_path), mock.patch.dict(server.jobs_db, clear=True):
        yield jid, out, xlsx


def _voters(resp):
    assert resp.status_code == 200, resp.text
    ws = openpyxl.load_workbook(io.BytesIO(resp.content))["Voters"]
    return {ws.cell(r, 1).value: [ws.cell(r, c).value for c in range(1, 10)] for r in range(2, ws.max_row + 1)}


def _edit(client, jid, *edits):
    return client.post(f"/api/edit/{jid}", json={"edits": [dict(zip(("page", "card", "column", "value"), e)) for e in edits]})


def test_save_then_download_shows_the_new_value(job):
    jid, _, _ = job
    c = TestClient(server.app)
    r = _edit(c, jid, (3, 1, "Name", "TEST NAME"))
    body = r.json()
    assert r.status_code == 200 and body["saved"] and body["workbook_written"] and body["message"].startswith("Saved")
    assert body["result"]["verdict"] == "VERIFIED" and body["result"]["yellow_cells"] == 0
    d = c.get(f"/api/download/{jid}")
    assert "no-store" in d.headers["cache-control"]
    assert _voters(d)[1][2] == "TEST NAME"


def test_five_edits_survive_a_server_restart(job):
    jid, _, _ = job
    c = TestClient(server.app)
    five = [(3, 1, "Name", "TEST NAME"), (3, 2, "Age", "44"), (3, 3, "House No", "9-9"),
            (3, 4, "Father Name", "SAMPLE FATHER"), (3, 5, "Voter ID", "XYZ7654321")]
    for e in five:
        assert _edit(c, jid, e).json()["workbook_written"]
    server.jobs_db.clear()                                     # the restart: nothing left in memory
    st = c.get(f"/api/status/{jid}").json()
    assert st["status"] == "completed" and st["result"]["human_edits"] == 5 and st["result"]["verdict"] == "VERIFIED"
    rows = _voters(c.get(f"/api/download/{jid}"))
    assert (rows[1][2], rows[2][5], rows[3][4], rows[4][3], rows[5][1]) == ("TEST NAME", 44, "9-9", "SAMPLE FATHER", "XYZ7654321")
    found = c.get(f"/api/rows/{jid}", params={"q": "3/4"}).json()["rows"]
    assert found[0]["values"]["Father Name"] == "SAMPLE FATHER" and found[0]["human_edited"] == ["Father Name"]


def test_any_row_can_be_found_and_edited_blank_or_unreadable(job):
    jid, _, _ = job
    c = TestClient(server.app)
    assert [r["card"] for r in c.get(f"/api/rows/{jid}", params={"q": "ABC0000004"}).json()["rows"]] == [4]
    assert [r["card"] for r in c.get(f"/api/rows/{jid}", params={"q": "6"}).json()["rows"]] == [6]      # serial
    r = c.post(f"/api/edit/{jid}", json={"edits": [{"page": 3, "card": 2, "column": "House No", "value": "", "mark": "blank"},
                                                   {"page": 3, "card": 1, "column": "Name", "mark": "unreadable"}]})
    res = r.json()["result"]
    assert r.status_code == 200 and res["yellow_cells"] == 1 and res["verdict"] == "NOT VERIFIED"
    assert res["unresolved"][0]["reason"] == H.UNREADABLE_REASON
    assert _voters(c.get(f"/api/download/{jid}"))[2][4] in ("", None)


@pytest.mark.skipif(sys.platform != "win32", reason="Excel-style file locks are a Windows behaviour")
def test_locked_excel_keeps_the_edit_and_says_so(job):
    jid, _, xlsx = job
    c = TestClient(server.app)
    with excel_style_lock(xlsx):
        r = _edit(c, jid, (3, 1, "Name", "TEST NAME"))
        body = r.json()
        assert r.status_code == 200 and body["saved"] and body["workbook_written"] is False
        assert "open in another program" in body["message"] and body["result"]["workbook_stale"] is True
        d = c.get(f"/api/download/{jid}")                      # never hand out the stale file
        assert d.status_code == 409 and "open in another program" in d.json()["detail"]
        assert c.post(f"/api/rewrite/{jid}").json()["workbook_written"] is False
    assert _voters(c.get(f"/api/download/{jid}"))[1][2] == "TEST NAME"   # written as soon as the file is free
    assert c.post(f"/api/rewrite/{jid}").json()["workbook_written"] is True


def test_invalid_job_or_card_id(job):
    jid, _, _ = job
    c = TestClient(server.app)
    for url in ("/api/edit/nothere1", "/api/rewrite/nothere1"):
        r = c.post(url, json={"edits": [{"page": 3, "card": 1, "column": "Name", "value": "TEST NAME"}]})
        assert r.status_code == 404 and r.json()["detail"] == "Job ID not found."
    for url in ("/api/download/nothere1", "/api/rows/nothere1", "/api/status/..%2Fetc"):
        assert c.get(url).status_code == 404
    r = _edit(c, jid, (3, 77, "Name", "TEST NAME"))
    assert r.status_code == 422 and "card not found" in r.json()["errors"][0]["error"]
    r = _edit(c, jid, (3, 1, "Nickname", "X"))
    assert r.status_code == 400 and "Unknown column" in r.json()["detail"]
    assert c.post(f"/api/edit/{jid}", json={"edits": "x"}).status_code == 400
    assert not H.load_saved_edits(server.JOBS_DIR / jid)


def test_server_errors_are_json_not_plain_text(job):
    jid, _, _ = job
    c = TestClient(server.app, raise_server_exceptions=False)
    with mock.patch.object(server, "apply_edits", side_effect=RuntimeError("disk full")):
        r = _edit(c, jid, (3, 1, "Name", "TEST NAME"))
    assert r.status_code == 500 and r.json()["detail"] == "Server error: RuntimeError: disk full"


def test_completed_job_without_results_is_reported(tmp_path):
    out = tmp_path / "gone0001"
    out.mkdir()
    (out / "job.json").write_text(json.dumps({"job_id": "gone0001", "filename": "t.pdf", "status": "completed"}), encoding="utf-8")
    with mock.patch.object(server, "JOBS_DIR", tmp_path), mock.patch.dict(server.jobs_db, clear=True):
        st = TestClient(server.app).get("/api/status/gone0001").json()
    assert st["status"] == "failed" and "missing" in st["error"]


def test_conversion_interrupted_by_restart_is_reported(tmp_path):
    out = tmp_path / "dead0001"
    out.mkdir()
    (out / "job.json").write_text(json.dumps({"job_id": "dead0001", "filename": "t.pdf", "status": "processing"}), encoding="utf-8")
    with mock.patch.object(server, "JOBS_DIR", tmp_path), mock.patch.dict(server.jobs_db, clear=True):
        st = TestClient(server.app).get("/api/status/dead0001").json()
    assert st["status"] == "failed" and "restarted" in st["error"]


def test_download_carries_count_headers(job):
    jid, _, _ = job
    c = TestClient(server.app)
    _edit(c, jid, (3, 1, "Name", "TEST NAME"))
    h = c.get(f"/api/download/{jid}").headers
    assert (h["x-verdict"], h["x-rows"], h["x-active"], h["x-deleted"], h["x-yellow-cells"], h["x-human-edits"]) == \
        ("VERIFIED", "6", "5", "1", "0", "1")


def test_delete_job_removes_every_file(job, tmp_path):
    jid, out, _ = job
    c = TestClient(server.app)
    up = tmp_path / "uploads" / jid
    up.mkdir(parents=True)
    (up / "t.pdf").write_bytes(b"%PDF-1.4")
    with mock.patch.object(server, "UPLOADS_DIR", tmp_path / "uploads"):
        r = c.delete(f"/api/job/{jid}")
    assert r.status_code == 200 and r.json()["deleted"] == jid
    assert not out.exists() and not up.exists()
    assert c.get(f"/api/status/{jid}").status_code == 404
    assert c.delete(f"/api/job/{jid}").status_code == 404


def test_running_job_cannot_be_deleted(job):
    jid, out, _ = job
    c = TestClient(server.app)
    c.get(f"/api/status/{jid}")
    server.jobs_db[jid]["status"] = "processing"
    assert c.delete(f"/api/job/{jid}").status_code == 409 and out.exists()
