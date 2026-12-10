"""
Turbocharged Scanner for ALL Remaining Unscanned Crops in the 55 Volumes:
1. Uses ALL CPU cores (ProcessPoolExecutor) to read, size-check, extract features,
   and batch-score with prose_noise_prefilter.pkl (99.04% formula recall).
2. Runs GPU inference (A1 + A2 + B6) strictly on surviving unscanned crops,
   saving incremental checkpoints per chunk so progress is never lost.
"""
import collections
import concurrent.futures
import gc
import json
import os
import pickle
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

import cv2
import numpy as np
import torch

SCRIPT_DIR = r"D:\Leibniz_Math_Research\scripts"
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
for p in (SCRIPT_DIR, COMER_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from train_prose_noise_prefilter import extract_crop_features, MODEL_OUT as PREFILTER_PKL
import eval_upgraded_v13_v6_page_engine as eup
from comer.datamodule import vocab
from leibniz_math_structure_tools import MathGrammarFSM
from leibniz_linear_scan_brain_b_v6 import LeibnizLinearScanNetV6
from train_brain_a_v13_full import load_comer_v13_checkpoint, CKPT_V13_OUT
from train_brain_b_v6_full import OUT_CKPT as CKPT_B6_BASE
from train_flywheel_hard_fixes import B6_FW_OUT

CKPT_B6_BEST = B6_FW_OUT if os.path.exists(B6_FW_OUT) else CKPT_B6_BASE
ALL_JSON = r"D:\Leibniz_Math_Research\outputs\LH35_ALL_55_VOLS_FORMULAS.json"
CROPS_DIR = r"E:\Leibniz_LH35_Crops"
OUT_DIR = r"D:\Leibniz_Math_Research\outputs\remaining_turbo_scan"
CANDIDATES_CACHE = os.path.join(OUT_DIR, "surviving_candidates.json")


def _worker_check_crop(fp: str):
    g = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape[0] < 14 or g.shape[1] < 14 or float(g.std()) < 10.0:
        return ("blank", fp, None)
    if g.shape[0] > 185 or g.shape[1] > 760:
        return ("oversized", fp, None)
    feat = extract_crop_features(fp)
    if feat is None:
        return ("blank", fp, None)
    return ("feat", fp, feat)


def cpu_prefilter_all(unscanned_paths):
    t0 = time.time()
    with open(PREFILTER_PKL, "rb") as f:
        pf = pickle.load(f)
    pf_model = pf["model"]
    pf_th = float(pf["threshold"])

    workers = max(2, (os.cpu_count() or 4))
    print(f"[STAGE 1: TURBO CPU PREFILTER] Total unscanned={len(unscanned_paths)} | Workers={workers} | th={pf_th:.3f}", flush=True)

    stats = collections.Counter()
    surviving = []
    batch_fps, batch_feats = [], []
    BATCH = 4096

    def flush_batch():
        if not batch_feats:
            return
        X = np.array(batch_feats, dtype=np.float32)
        probs = pf_model.predict_proba(X)[:, 1]
        for fp, pr in zip(batch_fps, probs):
            if pr >= pf_th:
                surviving.append(fp)
                stats["survived"] += 1
            else:
                stats["prose_rejected"] += 1
        batch_fps.clear()
        batch_feats.clear()

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (kind, fp, feat) in enumerate(ex.map(_worker_check_crop, unscanned_paths, chunksize=256), 1):
            if kind == "feat":
                batch_fps.append(fp)
                batch_feats.append(feat)
                if len(batch_feats) >= BATCH:
                    flush_batch()
            else:
                stats[kind] += 1
            if i % 50000 == 0 or i == len(unscanned_paths):
                flush_batch()
                print(
                    f"  [CPU {i}/{len(unscanned_paths)} | {time.time()-t0:.1f}s] "
                    f"Survived={stats['survived']} | ProseRejected={stats['prose_rejected']} "
                    f"| Oversized={stats['oversized']} | Blank={stats['blank']}",
                    flush=True,
                )
    flush_batch()
    return surviving, dict(stats)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_d = json.load(open(ALL_JSON, encoding="utf-8"))
    vols_55 = {r["vol"] for r in all_d["formulas"]}
    admitted = {r["file"] for r in all_d["formulas"]}

    if os.path.exists(CANDIDATES_CACHE):
        cache = json.load(open(CANDIDATES_CACHE, encoding="utf-8"))
        surviving = cache["surviving"]
        print(f"Loaded cached surviving candidates: {len(surviving)}", flush=True)
    else:
        unscanned = []
        for e in os.scandir(CROPS_DIR):
            if e.is_file() and e.name.endswith(".jpg"):
                vol = e.name.split("_")[0]
                if vol in vols_55 and e.name not in admitted:
                    unscanned.append(e.path)
        unscanned.sort()
        surviving, stats = cpu_prefilter_all(unscanned)
        json.dump({"stats": stats, "surviving": surviving}, open(CANDIDATES_CACHE, "w", encoding="utf-8"))
        print(f"Saved {len(surviving)} surviving candidates -> {CANDIDATES_CACHE}", flush=True)

    # Check already processed chunks
    done_files = set()
    results_jsonl = os.path.join(OUT_DIR, "turbo_scan_results.jsonl")
    if os.path.exists(results_jsonl):
        with open(results_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_files.add(json.loads(line)["file"])
        print(f"Resuming GPU scan: {len(done_files)} already done", flush=True)

    todo = [fp for fp in surviving if os.path.basename(fp) not in done_files]
    print(f"[STAGE 2: GPU SCAN] Remaining to scan on GPU: {len(todo)}", flush=True)
    if not todo:
        print("ALL_DONE", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fsm = MathGrammarFSM()
    brain_a1 = load_comer_v13_checkpoint(CKPT_V13_OUT, device)
    brain_a2 = eup.build_soup_lean(device)
    brain_b = LeibnizLinearScanNetV6(vocab_size=len(vocab)).to(device)
    ck_b = torch.load(CKPT_B6_BEST, map_location="cpu", weights_only=False)
    brain_b.load_state_dict(ck_b["state_dict"])
    brain_b.eval()
    del ck_b; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    CHUNK = 400
    t_gpu = time.time()
    green_tot, yellow_tot = 0, 0
    for start in range(0, len(todo), CHUNK):
        batch_fps = todo[start : start + CHUNK]
        valid_items = [(fp, "") for fp in batch_fps]
        res = eup.run_upgraded_benchmark(
            f"Turbo {start}..{start+len(batch_fps)}",
            valid_items, brain_a1, brain_a2, brain_b, device, fsm,
            brain_b_aux=None, verbose_diff=False, enable_page_pass=False, fast_prod=True,
        )
        with open(results_jsonl, "a", encoding="utf-8") as out_f:
            for (fp, _), det in zip(valid_items, res["details"]):
                fn = os.path.basename(fp)
                rec = {
                    "vol": fn.split("_")[0],
                    "page": "_".join(fn.split("_")[:2]),
                    "file": fn,
                    "path": fp,
                    "gate4": det["gate4"],
                    "ensemble": det["ensemble"],
                }
                if det["gate4"] == "GREEN":
                    green_tot += 1
                else:
                    yellow_tot += 1
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done_now = start + len(batch_fps)
        rate = done_now / max(1.0, time.time() - t_gpu)
        eta_h = (len(todo) - done_now) / max(0.01, rate) / 3600.0
        print(
            f"  [GPU {done_now}/{len(todo)} | {time.time()-t_gpu:.0f}s | {rate:.2f} img/s | ETA {eta_h:.1f}h] "
            f"GREEN+={green_tot} YELLOW+={yellow_tot}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("TURBO_SCAN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
