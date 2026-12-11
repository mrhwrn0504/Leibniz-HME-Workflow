"""
Production Volume Scanner for Official LH 35 Crops (E:\\Leibniz_LH35_Crops):
1. Scans all *_p*.jpg formula crops for a target volume (e.g. --vol 00068142).
2. Runs the full upgraded 4-brain engine (Brain A1 V13 FPN + Brain A2 Soup + Brain B6 + Brain B5 + Visual Mirror).
3. Separates results via the 4-Gate Zero-Tolerance Controller into:
   - GREEN: ~99.3%-100% purity -> directly admitted into the finished formula library
   - YELLOW: flagged for visual inspection (with contact-sheet PNGs generated for fast, accurate review)
4. Saves JSON, finished Green LaTeX list, Yellow contact sheets, and a clean HTML inspection report.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

import re
import sys
import gc
import json
import time
import pickle
import argparse
import cv2
import numpy as np
import torch

cv2.setNumThreads(2)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False

SCRIPT_DIR = r"D:\Leibniz_Math_Research\scripts"
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
for p in (SCRIPT_DIR, COMER_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_dual_brain_ensemble as edb
import eval_upgraded_v13_v6_page_engine as eup
from comer.datamodule import vocab
from leibniz_math_structure_tools import MathGrammarFSM
from leibniz_linear_scan_brain_b import LeibnizLinearScanNet
from leibniz_linear_scan_brain_b_v6 import LeibnizLinearScanNetV6
from train_brain_a_v13_full import load_comer_v13_checkpoint, CKPT_V13_OUT
from train_brain_b_v6_full import OUT_CKPT as CKPT_B6_BASE
from train_flywheel_hard_fixes import B6_FW_OUT
from train_prose_noise_prefilter import extract_crop_features, MODEL_OUT as PREFILTER_PKL

CKPT_B6_BEST = B6_FW_OUT if os.path.exists(B6_FW_OUT) else CKPT_B6_BASE
MASTER_LEDGER = r"D:\Leibniz_Math_Research\outputs\production_master_ledger.json"

CROPS_DIR = r"E:\Leibniz_LH35_Crops"
OUT_ROOT = r"D:\Leibniz_Math_Research\outputs"


def natural_sort_key(fname: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", fname)]


def build_yellow_contact_sheets(yellow_items, out_dir, per_sheet=18):
    """Renders clean, legible contact sheets of YELLOW items for visual verification."""
    os.makedirs(out_dir, exist_ok=True)
    sheet_paths = []
    for s_idx in range(0, len(yellow_items), per_sheet):
        chunk = yellow_items[s_idx:s_idx + per_sheet]
        row_h = 110
        canvas_w = 1280
        canvas_h = 44 + len(chunk) * row_h
        canvas = np.full((canvas_h, canvas_w, 3), 248, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"YELLOW REVIEW SHEET {s_idx // per_sheet + 1} (items {s_idx + 1}..{s_idx + len(chunk)})",
            (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2,
        )
        for ri, it in enumerate(chunk):
            y0 = 44 + ri * row_h
            cv2.line(canvas, (10, y0), (canvas_w - 10, y0), (210, 210, 210), 1)
            img = cv2.imread(it["path"])
            if img is not None:
                ih, iw = img.shape[:2]
                scale = min((row_h - 14) / max(1, ih), 520.0 / max(1, iw))
                nh, nw = max(8, int(round(ih * scale))), max(8, int(round(iw * scale)))
                rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                canvas[y0 + 7:y0 + 7 + nh, 16:16 + nw] = rs
            # Print ID, filename, gate reason, and top candidates
            x_txt = 555
            cv2.putText(canvas, f"{it['yid']} | {it['file']} | reason={it['gate4']}", (x_txt, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 40, 20), 1)
            cv2.putText(canvas, f"ENS: {it['ensemble'][:72]}", (x_txt, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 90, 20), 1)
            cv2.putText(canvas, f"A1 : {it['a1'][:72]}", (x_txt, y0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (60, 60, 60), 1)
            cv2.putText(canvas, f"A2 : {it['a2'][:34]} | B6: {it['b6'][:34]}", (x_txt, y0 + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 120), 1)
        out_png = os.path.join(out_dir, f"yellow_sheet_{s_idx // per_sheet + 1:02d}.png")
        cv2.imwrite(out_png, canvas)
        sheet_paths.append(out_png)
    return sheet_paths


def scan_single_volume(vol: str, brain_a1, brain_a2, brain_b, device, fsm, prefilter=None, skip_done=False):
    t0 = time.time()
    out_dir = os.path.join(OUT_ROOT, f"production_scan_{vol}")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"vol_{vol}_scan_results.json")

    already_done = set()
    if skip_done and os.path.exists(out_json):
        try:
            prev = json.load(open(out_json, encoding="utf-8"))
            for k in ("green_items", "yellow_items", "skipped", "prefiltered_prose", "held_out_oversized"):
                for r in prev.get(k, []):
                    if "file" in r:
                        already_done.add(r["file"])
        except Exception:
            pass

    vol_files = []
    for e in os.scandir(CROPS_DIR):
        if e.is_file() and e.name.startswith(f"{vol}_") and "_p" in e.name and e.name.lower().endswith((".jpg", ".png")):
            if e.name not in already_done:
                vol_files.append(e.path)
    vol_files.sort(key=lambda p: natural_sort_key(os.path.basename(p)))
    print(f"=== PRODUCTION SCAN VOL {vol} | New *_p* crops={len(vol_files)} (skipped_existing={len(already_done)}) ===", flush=True)
    if not vol_files:
        print("No new crops to scan!", flush=True)
        return None

    valid_items, skipped, oversized, prefiltered_prose = [], [], [], []
    pf_model = prefilter["model"] if prefilter is not None else None
    pf_th = max(float(prefilter["threshold"]), 0.30) if prefilter is not None else 0.0
    for fp in vol_files:
        g = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        if g is None or g.shape[0] < 14 or g.shape[1] < 14 or float(g.std()) < 10.0:
            skipped.append({"file": os.path.basename(fp), "path": fp, "reason": "blank_or_tiny"})
        elif g.shape[0] > 185 or g.shape[1] > 760:
            oversized.append({"file": os.path.basename(fp), "path": fp, "shape": list(g.shape[:2])})
        else:
            if pf_model is not None:
                feat = extract_crop_features(fp)
                if feat is not None:
                    prob_f = float(pf_model.predict_proba(np.array([feat], dtype=np.float32))[0, 1])
                    if prob_f < pf_th:
                        prefiltered_prose.append({"file": os.path.basename(fp), "path": fp, "prob_formula": round(prob_f, 4)})
                        continue
            valid_items.append((fp, ""))
    print(
        f"  Normal formula crops={len(valid_items)} | Prefiltered_prose={len(prefiltered_prose)} "
        f"| Oversized(held_out)={len(oversized)} | Skipped blank/tiny={len(skipped)}",
        flush=True,
    )

    res = eup.run_upgraded_benchmark(
        f"Production Vol {vol}", valid_items, brain_a1, brain_a2, brain_b, device, fsm,
        brain_b_aux=None, verbose_diff=True, enable_page_pass=True, fast_prod=True,
    )

    records, green_items, yellow_items = [], [], []
    for (fp, _), det in zip(valid_items, res["details"]):
        fn = os.path.basename(fp)
        pg = "_".join(fn.split("_")[:2])
        rec = {
            "idx": det["idx"], "file": fn, "page": pg, "path": fp,
            "gate4": det["gate4"], "ensemble": det["ensemble"],
            "a1": det["a1"], "a2": det["a2"], "b6": det["b6"],
        }
        records.append(rec)
        if det["gate4"] == "GREEN":
            green_items.append(rec)
        else:
            rec_y = dict(rec)
            rec_y["yid"] = f"Y{len(yellow_items) + 1:03d}"
            yellow_items.append(rec_y)

    held_out_oversized = []
    for ov in oversized:
        fn = ov["file"]
        pg = "_".join(fn.split("_")[:2])
        held_out_oversized.append({
            "idx": len(records) + len(held_out_oversized) + 1, "file": fn, "page": pg, "path": ov["path"],
            "gate4": f"oversized_{ov['shape'][0]}x{ov['shape'][1]}",
        })

    sheets = build_yellow_contact_sheets(yellow_items, os.path.join(out_dir, "yellow_sheets"), per_sheet=18)

    out_json = os.path.join(out_dir, f"vol_{vol}_scan_results.json")
    summary = {
        "volume": vol,
        "elapsed_s": round(time.time() - t0, 1),
        "total_crops": len(vol_files),
        "skipped_blank_tiny": len(skipped),
        "prefiltered_prose_count": len(prefiltered_prose),
        "oversized_held_out_count": len(held_out_oversized),
        "scanned_valid": len(valid_items),
        "green_count": len(green_items),
        "yellow_count": len(yellow_items),
        "yellow_sheets": sheets,
        "skipped": skipped,
        "prefiltered_prose": prefiltered_prose,
        "held_out_oversized": held_out_oversized,
        "green_items": green_items,
        "yellow_items": yellow_items,
    }
    json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    out_green_txt = os.path.join(out_dir, f"vol_{vol}_green_library.txt")
    with open(out_green_txt, "w", encoding="utf-8") as f:
        for g_it in green_items:
            f.write(f"{g_it['file']}\t{g_it['ensemble']}\n")

    print(
        f"\n=== VOL {vol} SCAN COMPLETE ({summary['elapsed_s']}s) ===\n"
        f"  Valid={len(valid_items)} | GREEN={len(green_items)} ({len(green_items)/max(1,len(valid_items))*100:.1f}%) "
        f"| YELLOW={len(yellow_items)} ({len(sheets)} review sheets)\n"
        f"  Results -> {out_json}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vol", type=str, default="00068142")
    parser.add_argument("--vols", type=str, default="", help="Comma-separated volumes to scan sequentially without reloading models")
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    target_vols = [v.strip().zfill(8) for v in args.vols.split(",") if v.strip()] if args.vols.strip() else [args.vol.strip().zfill(8)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fsm = MathGrammarFSM()
    print(f"=== LOADING PRODUCTION TEAM | A1={os.path.basename(CKPT_V13_OUT)} | B6={os.path.basename(CKPT_B6_BEST)} ===", flush=True)
    brain_a1 = load_comer_v13_checkpoint(CKPT_V13_OUT, device)
    brain_a2 = eup.build_soup_lean(device)

    brain_b = LeibnizLinearScanNetV6(vocab_size=len(vocab)).to(device)
    ck_b = torch.load(CKPT_B6_BEST, map_location="cpu", weights_only=False)
    brain_b.load_state_dict(ck_b["state_dict"])
    brain_b.eval()
    del ck_b; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    prefilter = None
    if os.path.exists(PREFILTER_PKL):
        with open(PREFILTER_PKL, "rb") as f:
            prefilter = pickle.load(f)
        print(f"=== LOADED CPU PRE-FILTER (th={prefilter['threshold']:.3f}, FormulaRecall={prefilter['formula_recall']*100:.2f}%) ===", flush=True)

    for vol in target_vols:
        scan_single_volume(vol, brain_a1, brain_a2, brain_b, device, fsm, prefilter=prefilter, skip_done=args.skip_done)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
