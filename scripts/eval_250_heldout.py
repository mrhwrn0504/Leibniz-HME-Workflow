"""
Full 250-Question Held-Out Exam (Zero Data Contamination)
Evaluates Baseline (Cycle 0) vs Evolved (Cycle 18) vs Evolved + Math-Examiner Guardrail
across Level 1 (100 Simple), Level 2 (100 Medium), and Level 3 (50 Complex) formulas.
"""

import os
import sys
import json
import time
import re
import cv2
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMER_REPO not in sys.path:
    sys.path.insert(0, COMER_REPO)

import comer_sympy_hybrid as csh
from comer.lit_comer import LitCoMER
from finetune_comer_v2 import curate_and_classify_samples

CKPT_BASE = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v3_curriculum_epoch=01_val_loss=0.525.ckpt"
CKPT_C18 = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_night_c18_e04.ckpt"


def clean_parchment(gray):
    blur = cv2.GaussianBlur(gray, (41, 41), 0)
    return (gray.astype("float32") / (blur.astype("float32") + 1e-5) * 225.0).clip(0, 255).astype("uint8")


def levenshtein_tokens(s1: str, s2: str) -> int:
    t1, t2 = s1.split(), s2.split()
    m, n = len(t1), len(t2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if t1[i - 1] == t2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def apply_math_examiner_guardrail(nbest):
    """
    Re-ranks top beam candidates using deterministic math & anti-hallucination rules:
    1. Penalize leading '\\etc' ghost tokens at the start of an expression.
    2. Penalize nonsensical '\\frac { 0 } { ... }' when another candidate has a variable.
    3. Penalize unbalanced braces.
    """
    if not nbest:
        return ""
    best_cand = nbest[0][0]
    best_adj_score = -1e9
    for latex, score in nbest:
        adj = float(score)
        toks = latex.split()
        # Rule 1: Ban/heavily penalize leading \etc ghost prefix
        if toks and toks[0] == r"\etc":
            adj -= 0.8
        # Rule 2: Penalize \frac { 0 } { x } mathematical nonsense
        if r"\frac { 0 }" in latex:
            adj -= 1.2
        # Rule 3: Penalize unbalanced braces
        if latex.count("{") != latex.count("}"):
            adj -= 2.0
        if adj > best_adj_score:
            best_adj_score = adj
            best_cand = latex

    # Strip leading \etc if it still slipped through
    stripped = re.sub(r"^(?:\\etc\s+)+", "", best_cand).strip()
    return stripped if stripped else best_cand


def evaluate_model(ckpt_path, samples_by_tier, device, use_guardrail=False, num_loops=1):
    model = LitCoMER.load_from_checkpoint(ckpt_path, map_location=device, ckpt_path=None).eval().to(device)
    if hasattr(model, "set_num_loops"):
        model.set_num_loops(num_loops)
    summary = {}
    all_dist, all_toks, all_exact, all_n = 0, 0, 0, 0
    error_samples = []

    for lvl, items in samples_by_tier.items():
        lvl_dist, lvl_toks, lvl_exact, lvl_n = 0, 0, 0, 0
        for fpath, gt, _ in items:
            if not os.path.exists(fpath):
                continue
            gray = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            cleaned = clean_parchment(gray)
            rgb = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
            prep = csh.safe_prepare_crop(rgb)
            if prep is None:
                continue
            img_t, mask_t = prep

            with torch.no_grad():
                nbest = csh.decode_nbest_comer(model, img_t.to(device), mask_t.to(device), beam_size=3, top_k=3)

            raw_pred = nbest[0][0] if nbest else ""
            pred = apply_math_examiner_guardrail(nbest) if use_guardrail else raw_pred

            dist = levenshtein_tokens(pred, gt)
            n_tok = len(gt.split())
            is_exact = (dist == 0)

            lvl_dist += dist
            lvl_toks += n_tok
            lvl_exact += (1 if is_exact else 0)
            lvl_n += 1

            if not is_exact and len(error_samples) < 15:
                error_samples.append({"level": lvl, "gt": gt, "pred": pred, "dist": dist})

        summary[f"Level_{lvl}"] = {
            "count": lvl_n,
            "exact_match_pct": round(lvl_exact / max(1, lvl_n) * 100, 2),
            "token_error_pct": round(lvl_dist / max(1, lvl_toks) * 100, 2),
        }
        all_dist += lvl_dist
        all_toks += lvl_toks
        all_exact += lvl_exact
        all_n += lvl_n

    summary["Overall"] = {
        "count": all_n,
        "exact_match_pct": round(all_exact / max(1, all_n) * 100, 2),
        "token_error_pct": round(all_dist / max(1, all_toks) * 100, 2),
    }
    summary["sample_errors"] = error_samples

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 250-Question Held-Out Exam on device: {device}")

    tiers = curate_and_classify_samples()
    val_by_tier = {
        1: tiers[1][-100:],
        2: tiers[2][-100:],
        3: tiers[3][-50:],
    }

    report = {}
    print("\n[1/3] Evaluating Baseline (Cycle 0)...")
    report["Cycle_0_Baseline"] = evaluate_model(CKPT_BASE, val_by_tier, device, use_guardrail=False)

    print("\n[2/3] Evaluating Cycle 18 (90 Epochs Raw)...")
    report["Cycle_18_Raw"] = evaluate_model(CKPT_C18, val_by_tier, device, use_guardrail=False)

    print("\n[3/3] Evaluating Cycle 18 + Math-Examiner Guardrail...")
    report["Cycle_18_Guarded"] = evaluate_model(CKPT_C18, val_by_tier, device, use_guardrail=True)

    out_path = r"D:\Leibniz_Math_Research\notes\exam_250_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    elapsed = round(time.time() - t0, 1)
    print(f"\n=== 250-QUESTION EXAM COMPLETE ({elapsed}s) ===")
    for name, res in report.items():
        ov = res["Overall"]
        l1 = res["Level_1"]
        l2 = res["Level_2"]
        l3 = res["Level_3"]
        print(f"\n【{name}】 (Total: {ov['count']})")
        print(f"  Overall : Exact={ov['exact_match_pct']}% | TokenErr={ov['token_error_pct']}%")
        print(f"  Level 1 : Exact={l1['exact_match_pct']}% | TokenErr={l1['token_error_pct']}%")
        print(f"  Level 2 : Exact={l2['exact_match_pct']}% | TokenErr={l2['token_error_pct']}%")
        print(f"  Level 3 : Exact={l3['exact_match_pct']}% | TokenErr={l3['token_error_pct']}%")


if __name__ == "__main__":
    main()
