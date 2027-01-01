"""Collect training crops for the trained field reader (src/engine/fieldnet.py).

Runs the normal extraction (without the agent, to save time) on each roll with PDF2XL_SAVE_FIELD_CROPS set, so every
single-part Serial / Age / Gender / House crop is saved exactly as the OCR engines saw it, next to the run_log.json
that labels it. Labels are joined later by tools/train_fieldnet.py (only cells both engines confirmed, or human edits).

usage: python tools/collect_fieldnet.py OUT_DIR ROLL.pdf [ROLL.pdf ...]
Output stays local (data/ is git-ignored): OUT_DIR/<roll stem>/{run_log.json, field_crops/*.png}.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    out_root = Path(sys.argv[1])
    for pdf in sys.argv[2:]:
        stem = Path(pdf).stem
        out = out_root / stem
        if (out / "run_log.json").exists() and (out / "field_crops").exists():
            print(f"skip {stem} (done)", flush=True)
            continue
        os.environ["PDF2XL_SAVE_FIELD_CROPS"] = str(out / "field_crops")
        from src.engine.run import run_single_pdf

        t = time.time()
        try:
            r = run_single_pdf(pdf, out, use_agent=False, save_crops=False)
            n = len(list((out / "field_crops").glob("*.png")))
            print(f"{stem}: rows {r['rows']} yellow {r['yellow_cells']} crops {n} in {time.time() - t:.0f}s", flush=True)
        except Exception as exc:
            print(f"{stem}: FAILED {exc}", flush=True)


if __name__ == "__main__":
    main()
