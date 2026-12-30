# Voter Extractor (Milestone 1 & Milestone 2)

Modular, local-first Indian Electoral Roll PDF conversion system focused on data integrity, full page auditability, and reproducible visual verification.

> **Current Implementation Scope:** **Milestone 1** (PDF inspection & page classification) and **Milestone 2** (configurable image preprocessing, invertible coordinate mapping, & visual comparison reporting), plus structural interface contracts preparing **Milestone 3** (layout & card segmentation). OCR and field extraction are intentionally not implemented yet.

## Directory Structure
- `app/` — CLI entrypoints (`main.py`), configuration (`config.py`), and Milestone 1–2 runner (`services/milestone1_2_runner.py`)
- `src/ingestion/` — PyMuPDF + optional `pikepdf` PDF inspector (`pdf_inspector.py`)
- `src/classification/` — Config-driven, non-hardcoded page classifier & CSV/JSON inventory exporter (`page_classifier.py`)
- `src/preprocessing/` — 11 configurable image operations, 6 preset profiles, homogeneous affine `CoordinateTransform`, and HTML/PNG visual comparison reporter
- `src/layout/` & `src/segmentation/` — Milestone 3 interface contracts (`contracts.py`)
- `configs/` — JSON rules for page classification and preprocessing profiles
- `tests/` — Unit and integration test suites

## Running on Windows PowerShell
```powershell
cd C:\Users\HP\Desktop\pdftoexcel\voter-extractor

python app/main.py "..\uploads\da5627f6\Booth 23 KAVURUVARIPALLE.pdf" --preview-dpi 150 --standard-dpi 300 --pages 1 2 3 15 31 32 33 34
```

## Running Tests
```powershell
python -m unittest discover -s tests -v
```
