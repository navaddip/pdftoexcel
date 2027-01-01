# Electoral Roll PDF to Excel

Converts an Indian Electoral Roll PDF into **one** workbook, `<pdf_name>_voters.xlsx`, in one automatic run
(v3.1.0): extraction → rescan → re-verification agent → export → verify. Counts are checked against the roll's own
first page and summary page, and the written file is reopened and compared. Cells that stay yellow can be fixed by a
person in the web UI; the same workbook is rewritten. Everything runs locally (Tesseract + RapidOCR); nothing is sent
anywhere, and no LLM decides any value.

## Output

**Sheet `Voters`** — one row for every printed serial (additions and deleted entries included):

| Serial No | Voter ID | Name | Father Name | House No | Age | Gender | Other Relation | Status |
|---|---|---|---|---|---|---|---|---|

- `Status` is `Active` or `Deleted`. Deleted cards are read in full (the DELETED stamp is removed first).
- `Father Name` only when the card says *Father*; for *Husband / Mother / Other* it stays blank and
  `Other Relation` holds e.g. `Husband: <name>`. Nothing is inferred from other voters.
- Names are kept exactly as printed. No guessing or autocorrect: a cell that two independent reads do not
  confirm is left as read and **highlighted yellow**. An unreadable card still gets a (yellow) row.

**Sheet `Check`** — the first-page figures (start/end serial, male, female, third gender, net total) and the
summary page as read, every count check with expected vs extracted, the reopened-workbook check, the verdict,
and the list of unresolved cells with every OCR read.

The verdict is `VERIFIED` only if total rows = end − start + 1, Active rows = net total, Active M/F/TG equal
the printed figures, no serial is missing or repeated, no Active Voter ID repeats, the summary page agrees,
the written file matches, and **no cell is unresolved**. Otherwise `NOT VERIFIED`, with the reasons listed.
Numbers are never hardcoded and rows are never invented to force a match.

## Use

```powershell
pip install -r requirements.txt            # plus Tesseract OCR 5 (auto-detected on Windows)

# Web UI: choose a PDF -> "Convert to Excel" -> "Download Excel"
python -m uvicorn server:app --host 127.0.0.1 --port 8000      # or: python run_app.py

# Command line (a PDF or a folder of PDFs)
python main.py "path\to\roll.pdf" -o output\roll
python main.py "path\to\folder" -o output\batch --fail-on-unverified

# Human fix of any cell in a finished run (same as Save in the web UI); --mark blank|unreadable is optional
python main.py --edit output\roll PAGE CARD "Name" "TEST NAME"
```

Options: `--workers N` / `PDF2XL_WORKERS=N` (default `min(8, CPUs/2)`), `--agent-seconds N` / `PDF2XL_AGENT_SECONDS`
(default 120), `--no-agent`, `--approve-layout` (extract a file that stopped on an unknown layout),
`CROSSCHECK_ALL_NAMES=1` (see below). Internal logs: `run_log.json`, `crops/` and `agent_crops/` next to the workbook.

## Re-verification agent and human fix

After extraction and rescan, `src/engine/agent.py` re-reads everything that failed (unreadable counts, unknown or
crashed pages, missing cards or serials, disagreeing or blank cells, text under the DELETED stamp, duplicate Voter IDs)
with crops and image variants the extraction did not use. A value is accepted only when Tesseract and RapidOCR agree on
the same new crop and image checks pass; at most 5 attempts per cell, 120 s in total. Everything else stays yellow with
all readings. In the web UI each yellow cell has an input beside the card crop, and **Edit any row** opens any row;
**Save** stores the edit in the job folder (`human_edits.json`), runs the checks again and rewrites the same workbook.
Edits survive a server restart and later re-runs; if the workbook is open in Excel the edit is kept and the page offers
**Retry**. See [docs/REVERIFY_AGENT.md](docs/REVERIFY_AGENT.md) and `PROJECT_KT.md` section 3 (v3.1.1).

v3.2.0 page: engine status badge (`/api/health`), elapsed timer, jobs with
Open / Delete, yellow-cell filter by column and a "how to check a result" guide. Operator guide, API reference,
quality procedure, troubleshooting, privacy and handoff: `PROJECT_KT.md` sections 8-17.

## Booth 23 results with the agent (v3.1.0, i7-13700H, 8 workers)

216.3 s (extraction 118.6 s + agent 97.2 s); 786 rows = 750 Active (375 M / 375 F / 0 TG) + 36 Deleted; all count
checks PASS; yellow cells 272 → 215 (57 cleared by the agent) → NOT VERIFIED until a person fixes the rest. On 8 other
rolls the agent also recovered missing serials and a misread summary page. 100 agent-cleared cells from 9 rolls were
compared with the cards: 100 correct (after 11 wrong values in earlier rounds led to tighter rules).

## Booth 23 results of v3.0.0 (before the agent)

| | Previous pipeline | Now |
|---|---|---|
| Time | 1404–1666 s (Step 2 re-verify alone 1177–1501 s)¹ | **139 s** CLI, 141 s via the web UI |
| Rows | 750 (deleted excluded) | **786** = 750 Active + 36 Deleted |
| Active M / F / TG | — | **375 / 375 / 0** = printed |
| Missing / repeated serials | 9 / — (some serials inferred from neighbours) | **0 / 0** |
| Blank Father Name on Father cards | ~5 | **0** (44 of 461 still yellow) |
| Yellow cells | 205 (7 columns, Active rows only) | 272 = 158 in the 36 stamped Deleted rows + 114 in 94 of the 750 Active rows |
| Verdict | NOT VERIFIED | NOT VERIFIED (only failing check: 272 unresolved cells) |

¹ both old-pipeline runs shared the CPU with other work; Step 1 alone took 162 s.

Hand check against the card images (every cell compared):

| Sample | Cells correct | Wrong but yellow | Wrong and not yellow | Rows fully correct |
|---|---|---|---|---|
| 100 random rows (seed 2027; also used to tune the rules) | 878 / 898 = 97.8 % | 20 | 0 | 87 / 100 |
| 50 fresh rows (seed 99; not used for tuning) | 443 / 449 = 98.7 % | 5 | 1 | 44 / 50 |
| 50 fresh rows with `CROSSCHECK_ALL_NAMES=1` (186 s) | 442 / 449 = 98.4 % | 7 | 0 | 43 / 50 |

The remaining silent error in default mode is a confident single Tesseract read of a name ("A SAMPLEDAI" for
"A SAMPLEDRI"); `CROSSCHECK_ALL_NAMES=1` sends every name through RapidOCR as well and turns such cases yellow.
"0 silent errors" was measured on the 50 untuned rows only (the 100-row sample was used to tune the rules).

## How it works

See [docs/SINGLE_RUN_ENGINE.md](docs/SINGLE_RUN_ENGINE.md) for the stages, the agreement rules and the profiling
findings (why the old pipeline was slow and where its errors came from). Code: `src/engine/`.

## Tests

```powershell
python -m pytest                                            # 130 passed, 1 skipped (131 with RUN_BOOTH23=1)
$env:RUN_BOOTH23="1"; python -m pytest tests/test_engine.py -k booth23    # full Booth 23 run (needs the fixture)
```

## Privacy

All processing is local. `.gitignore` excludes PDFs, workbooks, crops, `data/`, `uploads/`, `output/` and
`jobs_output/`; log output is PII-redacted (`src/security/logging_filter.py`).

## Legacy code

The previous two-pass pipeline, 7-column exporter and separate reverse-verify agent (`src/pipeline.py`,
`src/reverifier.py`, `src/excel_exporter.py`, `src/cross_verifier_agent/`) and the milestone documents in
`docs/MILESTONE_*.md` describe the old design. They are kept for reference and are not used by the UI or CLI.

v3.3.0: drop **any number of PDFs** at once (converted one after another, queue survives a restart, ZIP download of
the finished workbooks), **no size limit**, deleted voters shown in a **red zone** (no fix needed), and an optional
trained field reader that can only veto a value both OCR engines agreed on. See `PROJECT_KT.md` section 18.
