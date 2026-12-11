"""
Post-Scan Finalizer:
Merges newly scanned high-confidence GREEN formulas (and strictly gated YELLOW formulas)
from remaining_turbo_scan/turbo_scan_results.jsonl into LH35_ALL_55_VOLS_FORMULAS.json,
filtering out Latin headings (Prop., Lib., etc.) and blurry low-confidence guesses at the root.
"""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from leibniz_post_ocr_guardrails import is_latin_heading_or_prose, should_admit_yellow

ALL_JSON = r"D:\Leibniz_Math_Research\outputs\LH35_ALL_55_VOLS_FORMULAS.json"
TURBO_JSONL = r"D:\Leibniz_Math_Research\outputs\remaining_turbo_scan\turbo_scan_results.jsonl"
OUT_MERGED = r"D:\Leibniz_Math_Research\outputs\LH35_ALL_55_VOLS_FORMULAS_EXPANDED.json"


def main():
    base = json.load(open(ALL_JSON, encoding="utf-8"))
    existing = {r["file"] for r in base["formulas"]}
    added_green, added_yellow, rejected = 0, 0, 0

    with open(TURBO_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["file"] in existing:
                continue
            lx = r.get("ensemble", "").strip()
            if not lx or is_latin_heading_or_prose(lx):
                rejected += 1
                continue
            if r.get("gate4") == "GREEN":
                base["formulas"].append({
                    "vol": r["vol"], "page": r["page"], "file": r["file"],
                    "source": "GREEN_TURBO_NEW", "latex": lx, "path": r["path"],
                })
                existing.add(r["file"])
                added_green += 1
            elif should_admit_yellow(lx):
                base["formulas"].append({
                    "vol": r["vol"], "page": r["page"], "file": r["file"],
                    "source": "YELLOW_GATED_NEW", "latex": lx, "path": r["path"],
                })
                existing.add(r["file"])
                added_yellow += 1
            else:
                rejected += 1

    base["total_formulas"] = len(base["formulas"])
    base["total_vols"] = len({r["vol"] for r in base["formulas"]})
    json.dump(base, open(OUT_MERGED, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"MERGED_TOTAL={base['total_formulas']} (added GREEN={added_green}, gated YELLOW={added_yellow}, rejected_noise={rejected})")


if __name__ == "__main__":
    main()
