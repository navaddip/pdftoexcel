"""CLI entrypoint for voter-extractor Milestone 1 & Milestone 2."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.table import Table

from app.services.milestone1_2_runner import run_milestone1_and_2

console = Console()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Electoral Roll PDF Converter — Milestone 1 (Inspection/Classification) & Milestone 2 (Preprocessing)."
    )
    p.add_argument("pdf_path", type=str, help="Path to source electoral-roll PDF (read-only)")
    p.add_argument("--output-dir", type=str, default=None, help="Override CSV/JSON inventory output directory")
    p.add_argument("--intermediate-dir", type=str, default=None, help="Override previews & preprocessing output directory")
    p.add_argument("--preview-dpi", type=int, default=150, help="DPI for page inspection previews (default: 150)")
    p.add_argument("--standard-dpi", type=int, default=300, help="Base DPI for Milestone 2 preprocessing comparison (default: 300)")
    p.add_argument("--pages", type=int, nargs="*", default=None, help="Explicit representative 1-based page numbers for Milestone 2 visual report")
    p.add_argument("--profiles", type=str, nargs="*", default=None, help="Preprocessing profile names to compare")
    p.add_argument("--overrides", type=str, default=None, help="Optional JSON file mapping page_number -> category override")
    return p


def main() -> int:
    args = build_parser().parse_args()
    result = run_milestone1_and_2(
        pdf_path=Path(args.pdf_path),
        output_base=Path(args.output_dir) if args.output_dir else None,
        intermediate_base=Path(args.intermediate_dir) if args.intermediate_dir else None,
        preview_dpi=args.preview_dpi,
        standard_dpi=args.standard_dpi,
        profiles=args.profiles,
        representative_pages=args.pages,
        overrides_path=Path(args.overrides) if args.overrides else None,
    )

    inv = result["inventory"]
    m2 = result["milestone2_report"]

    console.print(f"\n[bold cyan]Document ID:[/bold cyan] {inv.document_id} (SHA256: {inv.sha256})")
    console.print(f"[bold]Pages:[/bold] {inv.page_count} | [bold]Categories:[/bold] {inv.category_counts}")
    console.print(f"[bold]Origins:[/bold] {inv.origin_counts} | [bold]Unknown Pages:[/bold] {inv.unknown_pages}")
    if inv.warnings:
        console.print(f"[yellow]Warnings:[/yellow] {inv.warnings}")

    tbl = Table(title=f"Page Inventory Summary — {inv.filename}")
    tbl.add_column("Page", justify="right")
    tbl.add_column("Category")
    tbl.add_column("Origin")
    tbl.add_column("Text Status")
    tbl.add_column("Img Cov", justify="right")
    tbl.add_column("Src DPI", justify="right")
    tbl.add_column("Cards Est", justify="right")
    tbl.add_column("Conf", justify="right")
    tbl.add_column("Profile")

    for p in inv.pages:
        tbl.add_row(
            str(p.page_number),
            p.page_category.value,
            p.page_origin_type.value,
            p.text_extraction_status.value,
            f"{p.image_coverage:.2f}",
            f"{p.source_image_max_dpi:.0f}" if p.source_image_max_dpi else "-",
            str(p.grid_card_candidates_estimate),
            f"{p.classification_confidence:.2f}",
            p.recommended_preprocessing_profile,
        )
    console.print(tbl)

    console.print("\n[bold green]Milestone 1 Inventory Files:[/bold green]")
    console.print(f"  JSON: {result['inventory_files']['json']}")
    console.print(f"  CSV : {result['inventory_files']['csv']}")
    console.print(f"  Previews: {result['preview_dir']}")
    console.print("\n[bold green]Milestone 2 Visual Comparison Outputs:[/bold green]")
    console.print(f"  HTML Report: {m2.html_report_path}")
    console.print(f"  JSON Meta  : {m2.metadata_json_path}")
    console.print(f"  Pages Eval : {[pg.page_number for pg in m2.pages_evaluated]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
