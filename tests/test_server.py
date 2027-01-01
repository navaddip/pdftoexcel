"""API tests for the single-run server: one upload, one automatic run, one Excel download."""

import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import server
from server import app


def _pdf(pages=1):
    """A tiny synthetic PDF (no voter data) that passes the upload checks."""
    import pymupdf

    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), "TEST PAGE")
    data = doc.tobytes()
    doc.close()
    return data


class TestServerEndpoints(unittest.TestCase):

    def setUp(self):
        # never write test jobs into the real jobs_output/ and uploads/ folders
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self._patches = [mock.patch.object(server, "JOBS_DIR", root / "jobs"), mock.patch.object(server, "UPLOADS_DIR", root / "uploads")]
        for p in self._patches:
            p.start()
        self.client = TestClient(app)

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def test_serve_index_html_has_single_convert_and_download(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Electoral Roll PDF to Excel", response.text)
        self.assertIn("Convert to Excel", response.text)
        self.assertIn("Download Excel", response.text)
        # old multi-download options are gone
        for gone in ("downloadReportBtn", "downloadBundleBtn", "downloadVerifiedBtn", "Reverse Cross-Verify"):
            self.assertNotIn(gone, response.text)

    def test_invalid_upload_format(self):
        response = self.client.post("/api/convert", files={"file": ("test.txt", b"dummy content", "text/plain")})
        self.assertEqual(response.status_code, 400)

    def test_upload_limits(self):
        r = self.client.post("/api/convert", files={"file": ("x.pdf", b"not a pdf at all", "application/pdf")})
        self.assertEqual(r.status_code, 400)
        self.assertIn("%PDF", r.json()["detail"])
        r = self.client.post("/api/convert", files={"file": ("x.pdf", b"%PDF-1.4 broken", "application/pdf")})
        self.assertEqual(r.status_code, 422)
        with mock.patch.object(server, "MAX_PDF_BYTES", 100):
            r = self.client.post("/api/convert", files={"file": ("x.pdf", _pdf(), "application/pdf")})
            self.assertEqual(r.status_code, 413)
        with mock.patch.object(server, "MAX_PAGES", 2):
            r = self.client.post("/api/convert", files={"file": ("x.pdf", _pdf(3), "application/pdf")})
            self.assertEqual(r.status_code, 422)
            self.assertIn("3 pages", r.json()["detail"])

    def test_health_reports_both_engines(self):
        r = self.client.get("/api/health")
        body = r.json()
        self.assertIn("tesseract", body)
        self.assertIn("rapidocr", body)
        self.assertEqual(body["version"], app.version)
        self.assertEqual(r.status_code, 200 if body["ok"] else 503)

    def test_removed_endpoints_are_gone(self):
        self.assertEqual(self.client.post("/api/convert-batch").status_code, 404)
        self.assertEqual(self.client.post("/api/reverse-verify/x").status_code, 404)
        self.assertEqual(self.client.get("/api/download/x/report").status_code, 404)
        self.assertEqual(self.client.get("/api/download/x/bundle").status_code, 404)

    def test_missing_job_404(self):
        self.assertEqual(self.client.get("/api/status/missing_job").status_code, 404)
        self.assertEqual(self.client.get("/api/download/missing_job").status_code, 404)
        self.assertEqual(self.client.get("/api/card-image/missing_job/3/1").status_code, 404)

    def test_one_run_one_download_named_after_pdf(self):
        """Upload -> run (engine mocked) -> exactly one download named <pdf_name>_voters.xlsx."""
        def fake_run(pdf_path, out_dir, progress=None, **kw):
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            xlsx = out / (Path(pdf_path).stem + "_voters.xlsx")
            xlsx.write_bytes(b"PK\x03\x04fake")
            progress("DONE", 100, "done")
            return {
                "verdict": "NOT VERIFIED", "rows": 1, "active": 1, "deleted": 0, "active_male": 1, "active_female": 0,
                "active_third": 0, "father_cards": 1, "blank_father_on_father_cards": 0, "yellow_cells": 0,
                "unreadable_rows": 0, "missing_serials": [], "repeated_serials": [], "duplicate_epics_active": [],
                "timings_s": {"total": 0.1}, "cover": None, "checks": [], "output_file": str(xlsx), "cards": [],
            }

        with mock.patch.object(server, "run_single_pdf", side_effect=fake_run), \
                mock.patch.object(server.threading, "Thread") as thread_cls:
            thread_cls.side_effect = lambda target, args, daemon: mock.Mock(start=lambda: target(*args))
            r = self.client.post("/api/convert", files={"file": ("Booth 9 TEST.pdf", _pdf(), "application/pdf")})
            self.assertEqual(r.status_code, 200)
            job_id = r.json()["job_id"]
        st = self.client.get(f"/api/status/{job_id}").json()
        self.assertEqual(st["status"], "completed")
        self.assertEqual(st["result"]["output_name"], "Booth 9 TEST_voters.xlsx")
        d = self.client.get(f"/api/download/{job_id}")
        self.assertEqual(d.status_code, 200)
        from urllib.parse import unquote

        self.assertIn("Booth 9 TEST_voters.xlsx", unquote(d.headers.get("content-disposition", "")))

    def test_human_edit_endpoint_rewrites_and_updates_result(self):
        import tempfile

        from tests.test_agent import _good_cards
        from tests.test_human_edit import _job, _yellow_name_cards

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            xlsx = _job(out, _yellow_name_cards())
            server.jobs_db["edit1"] = {"job_id": "edit1", "filename": "t.pdf", "status": "completed", "progress": {},
                                       "result": {}, "error": None, "output_dir": str(out), "output_file": str(xlsx)}
            bad = self.client.post("/api/edit/edit1", json={"edits": [{"page": 3, "card": 1, "column": "Age", "value": "5"}]})
            self.assertEqual(bad.status_code, 422)
            self.assertIn("18 to 120", bad.json()["errors"][0]["error"])
            ok = self.client.post("/api/edit/edit1", json={"edits": [{"page": 3, "card": 1, "column": "Name", "value": "TEST NAME"}]})
            self.assertEqual(ok.status_code, 200)
            res = ok.json()["result"]
            self.assertEqual((res["verdict"], res["yellow_cells"], res["human_edits"]), ("VERIFIED", 0, 1))
            self.assertEqual(self.client.get("/api/status/edit1").json()["result"]["verdict"], "VERIFIED")
            self.assertEqual(self.client.post("/api/edit/edit1", json={}).status_code, 400)
            del server.jobs_db["edit1"]

    def test_unknown_layout_waits_for_approval(self):
        def fake_run(pdf_path, out_dir, progress=None, approve_layout=False, **kw):
            if not approve_layout:
                return {"verdict": "STOPPED: unknown layout (approval needed)", "samples": []}
            raise RuntimeError("approved run reached the engine")

        with mock.patch.object(server, "run_single_pdf", side_effect=fake_run), \
                mock.patch.object(server.threading, "Thread") as thread_cls:
            thread_cls.side_effect = lambda target, args, daemon: mock.Mock(start=lambda: target(*args))
            job_id = self.client.post("/api/convert", files={"file": ("x.pdf", _pdf(), "application/pdf")}).json()["job_id"]
            self.assertEqual(self.client.get(f"/api/status/{job_id}").json()["status"], "needs_approval")
            self.assertEqual(self.client.get(f"/api/download/{job_id}").status_code, 400)
            self.assertEqual(self.client.post(f"/api/approve/{job_id}").status_code, 200)
        st = self.client.get(f"/api/status/{job_id}").json()
        self.assertEqual(st["status"], "failed")          # the approved run went on to the (mocked) engine
        self.assertIn("approved run", st["error"])


if __name__ == "__main__":
    unittest.main()
