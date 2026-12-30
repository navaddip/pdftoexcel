"""Orchestration service for Milestone 1 (PDF Inspection & Classification) and Milestone 2 (Preprocessing)."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import (
    INTERMEDIATE_DIR,
    LOGS_DIR,
    OUTPUT_DIR,
    check_compute_environment,
    check_optional_libraries,
    ensure_runtime_dirs,
)
from src.classification.page_classifier import PageClassifier
from src.ingestion.pdf_inspector import PDFInspector
from src.models import DocumentInventory, Milestone2Report
from src.preprocessing.pipeline import ImagePreprocessor
from src.preprocessing.visual_report import VisualComparisonReporter


def configure_logging(log_file: Path) -> logging.Logger:
    """Configure file + console logging (never logging voter PII)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("voter_extractor")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def run_milestone1_and_2(
    pdf_path: Path,
    output_base: Optional[Path] = None,
    intermediate_base: Optional[Path] = None,
    preview_dpi: int = 150,
    standard_dpi: int = 300,
    profiles: Optional[List[str]] = None,
    representative_pages: Optional[List[int]] = None,
    overrides_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute Milestone 1 (inspect every page, classify pages, render previews, save CSV+JSON)
    followed by Milestone 2 (run configurable preprocessing profiles with coordinate tracking
    and generate the HTML/PNG visual comparison report). Zero OCR or field extraction is run.
    """
    ensure_runtime_dirs()
    log = configure_logging(LOGS_DIR / "milestone1_2.log")

    opt_libs = check_optional_libraries()
    compute_env = check_compute_environment()
    log.info("Starting Milestone 1 & 2 | optional_libs=%s | compute=%s", opt_libs, compute_env)

    inspector = PDFInspector()
    classifier = PageClassifier()
    preprocessor = ImagePreprocessor()
    reporter = VisualComparisonReporter(inspector=inspector, preprocessor=preprocessor)

    doc_sha = inspector.compute_sha256(Path(pdf_path))
    doc_id = doc_sha[:16]

    out_dir = (output_base or OUTPUT_DIR) / doc_id
    inter_dir = (intermediate_base or INTERMEDIATE_DIR) / doc_id
    preview_dir = inter_dir / "previews"
    m2_dir = inter_dir / "preprocessing"

    log.info("Inspecting PDF file=%s | document_id=%s", Path(pdf_path).name, doc_id)
    doc_meta, page_metas, page_texts, warnings = inspector.inspect_document(
        pdf_path=Path(pdf_path),
        preview_dir=preview_dir,
        preview_dpi=preview_dpi,
        render_previews=True,
    )

    overrides = classifier.load_overrides_file(overrides_path)
    inventory: DocumentInventory = classifier.classify_document(
        doc_meta=doc_meta,
        page_metas=page_metas,
        page_texts=page_texts,
        preview_dir=preview_dir,
        warnings=warnings,
        overrides=overrides,
    )

    inv_files = classifier.save_inventory(inventory, out_dir / "milestone1")
    log.info(
        "Milestone 1 complete | pages=%d | categories=%s | origins=%s | unknown=%s",
        inventory.page_count,
        inventory.category_counts,
        inventory.origin_counts,
        inventory.unknown_pages,
    )

    m2_report: Milestone2Report = reporter.generate_report(
        pdf_path=Path(pdf_path),
        inventory=inventory,
        output_dir=m2_dir,
        profiles=profiles,
        standard_dpi=standard_dpi,
        representative_pages=representative_pages,
    )
    log.info(
        "Milestone 2 complete | pages_evaluated=%d | report=%s",
        len(m2_report.pages_evaluated),
        m2_report.html_report_path,
    )

    return {
        "inventory": inventory,
        "inventory_files": inv_files,
        "preview_dir": preview_dir,
        "milestone2_report": m2_report,
        "environment": {"optional_libs": opt_libs, "compute": compute_env},
    }
