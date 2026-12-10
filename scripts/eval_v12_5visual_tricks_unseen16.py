"""
V12 5 Plain-Sight Physical Visual Tricks + Dual-Champion Partnership (Soup + V11 Public)
Evaluates on our 16 BRAND-NEW UNPUBLISHED LH 35 Teacher-Audited Formulas (never seen in training!):
  Trick 1: Border-Bleed Eraser (purify_border_bleed)
  Trick 2: Long-Formula Mid-Gap Splitter (splits wide formulas at cleanest whitespace gap -> high-res left + right -> stitches back)
  Trick 3: Pure Black-and-White Ink Skeleton ("字骨头" view)
  Trick 4: 1.8x Crisp Magnifier (preserves tiny exponents like ^6 and numerator 't')
  Trick 5: Physical Fraction-Bar Detector (boosts \frac candidates when a real horizontal bar exists inside crop)
"""
import os
import sys
import json
import time
import math
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMER_REPO not in sys.path:
    sys.path.insert(0, COMER_REPO)

import comer_sympy_hybrid as csh
from comer.lit_comer import LitCoMER
from eval_250_heldout import clean_parchment
from eval_fast_cascade_soup_tta import build_model_soup, canonicalize_math
from eval_all8_ultra_engine import enhanced_guardrail
from eval_v4_all6_wild_ideas import forced_bidirectional_score
from leibniz_5layer_verifier import purify_border_bleed

UNPUB_16_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_unpublished.json"
CKPT_V11_PUB = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v11_public_crohme_leibniz.ckpt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\v12_5visual_tricks_unseen16.json"


# Trick 1 + Native clean
def view_purified_clean(gray):
    p = purify_border_bleed(gray)
    return cv2.cvtColor(clean_parchment(p), cv2.COLOR_GRAY2RGB)


# Trick 3: Pure Ink Skeleton ("字骨头")
def view_ink_skeleton(gray):
    p = clean_parchment(purify_border_bleed(gray))
    bw = cv2.adaptiveThreshold(p, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11)
    # Gentle morphological opening on white bg (thin dark strokes slightly without breaking)
    sk = cv2.dilate(bw, np.ones((2, 2), np.uint8), iterations=1)
    return cv2.cvtColor(sk, cv2.COLOR_GRAY2RGB)


# Trick 4: 1.8x Crisp Magnifier + CLAHE
def view_magnifier_crisp(gray):
    p = clean_parchment(purify_border_bleed(gray))
    h, w = p.shape[:2]
    if h < 140 and w < 620:
        p = cv2.resize(p, (int(w * 1.8), int(h * 1.8)), interpolation=cv2.INTER_CUBIC)
    cl = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8)).apply(p)
    blur = cv2.GaussianBlur(cl, (0, 0), 1.2)
    crisp = cv2.addWeighted(cl, 1.4, blur, -0.4, 0)
    return cv2.cvtColor(crisp, cv2.COLOR_GRAY2RGB)


# Trick 2: Long-Formula Mid-Gap Splitter
def find_mid_whitespace_split(gray):
    """If formula is wide (W >= 320 and W/H >= 3.2, or W >= 240 with a stacked fraction bar and W/H >= 2.2), find the cleanest vertical column gap in [35%..65%]."""
    p = clean_parchment(purify_border_bleed(gray))
    H, W = p.shape[:2]
    wide_single = (W >= 320 and (W / max(1, H)) >= 3.2)
    stacked_mixed = (W >= 240 and H >= 80 and (W / max(1, H)) >= 2.2 and has_internal_fraction_bar(gray))
    if not (wide_single or stacked_mixed):
        return None
    _, bw = cv2.threshold(p, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    col_sum = bw.sum(axis=0)
    x_lo, x_hi = int(W * 0.35), int(W * 0.65)
    sub = col_sum[x_lo:x_hi]
    best_rel = int(np.argmin(sub))
    # Only split if there is genuinely a near-empty whitespace gap (not slicing through a solid fraction bar!)
    if sub[best_rel] <= 255 * 2:
        split_x = x_lo + best_rel
        return gray[:, :split_x], gray[:, split_x:]
    return None


# Trick 5: Physical Fraction-Bar Detector (distinguishes real \frac from strike-through deletion lines!)
def has_internal_fraction_bar(gray) -> bool:
    """
    Checks if crop has a true horizontal fraction bar in [26%..74% H] WITH separated ink strictly
    above AND strictly below the bar inside the bar's horizontal x-span (rejects strike-through lines!).
    """
    p = clean_parchment(purify_border_bleed(gray))
    H, W = p.shape[:2]
    if H < 40 or W < 40:
        return False
    _, bw = cv2.threshold(p, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    y_top, y_bot = int(H * 0.26), int(H * 0.74)
    mid = bw[y_top:y_bot, :]
    bar_len = max(14, int(W * 0.20))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bar_len, 1))
    bars = cv2.morphologyEx(mid, cv2.MORPH_OPEN, horiz_kernel)
    ys, xs = np.where(bars > 0)
    if len(ys) == 0:
        return False
    y_bar = y_top + int(np.median(ys))
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    bar_w = x2 - x1
    # A strike-through line usually cuts all the way across a short single-line crop (H < 64 & bar_w > 0.78*W)
    if H < 64 and bar_w > int(W * 0.78):
        return False
    # True fraction bar must have meaningful ink strictly above (y < y_bar - 4) AND strictly below (y > y_bar + 4)
    above = bw[:max(1, y_bar - 4), x1:x2]
    below = bw[min(H - 1, y_bar + 5):, x1:x2]
    band_total = max(1.0, float(bw[:, x1:x2].sum()))
    above_ratio = float(above.sum()) / band_total
    below_ratio = float(below.sum()) / band_total
    return bool(above_ratio >= 0.14 and below_ratio >= 0.14)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = json.load(open(UNPUB_16_GOLD, encoding="utf-8"))
    n = len(items)
    print(f"=== V12 5 PHYSICAL VISUAL TRICKS + DUAL CHAMPION ON {n} UNPUBLISHED FORMULAS ===", flush=True)

    grays = [cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE) for it in items]
    votes = [defaultdict(float) for _ in range(n)]

    # Load Model 1: Old Champion Soup
    soup = build_model_soup(device)
    # Load Model 2: New V11 Public CROHME+Leibniz
    v11_pub = LitCoMER.load_from_checkpoint(CKPT_V11_PUB, map_location=device, ckpt_path=None).eval().to(device)
    if hasattr(v11_pub, "set_num_loops"):
        v11_pub.set_num_loops(2)

    for i, it in enumerate(items):
        g = grays[i]
        if g is None:
            continue
        has_bar = has_internal_fraction_bar(g)
        views = [
            (view_purified_clean(g), 1.30),
            (view_magnifier_crisp(g), 1.25),
            (view_ink_skeleton(g), 0.90),
        ]

        # Run BOTH champions across all 3 physical views!
        for m_obj, m_w in ((soup, 1.15), (v11_pub, 1.15)):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                for rgb, vw in views:
                    p_v = csh.safe_prepare_crop(rgb)
                    if p_v is None:
                        continue
                    nb = csh.decode_nbest_comer(m_obj, p_v[0].to(device), p_v[1].to(device), beam_size=4, top_k=4)
                    for rank, (cand, sc) in enumerate(nb):
                        c_fix = enhanced_guardrail(cand)
                        if not c_fix or c_fix.count("{") != c_fix.count("}"):
                            continue
                        bar_bonus = 1.25 if (has_bar and r"\frac" in c_fix) else 1.0
                        votes[i][c_fix] += (m_w * vw * bar_bonus / (1.0 + 0.75 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))

        # Trick 2: Long-Formula Mid-Gap Splitter (if wide!)
        split_pair = find_mid_whitespace_split(g)
        if split_pair is not None:
            g_left, g_right = split_pair
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                for m_obj in (soup, v11_pub):
                    pl = csh.safe_prepare_crop(view_magnifier_crisp(g_left))
                    pr = csh.safe_prepare_crop(view_magnifier_crisp(g_right))
                    if pl is not None and pr is not None:
                        nbl = csh.decode_nbest_comer(m_obj, pl[0].to(device), pl[1].to(device), beam_size=3, top_k=2)
                        nbr = csh.decode_nbest_comer(m_obj, pr[0].to(device), pr[1].to(device), beam_size=3, top_k=2)
                        if nbl and nbr:
                            stitched = enhanced_guardrail(f"{nbl[0][0]} {nbr[0][0]}".strip())
                            if stitched.count("{") == stitched.count("}"):
                                votes[i][stitched] += 1.15

    # Final evaluation + detailed side-by-side comparison
    exact_cnt = 0
    results = []
    for i, it in enumerate(items):
        gt = it["teacher_gold"]
        pred = max(votes[i].items(), key=lambda kv: kv[1])[0] if votes[i] else ""
        ok = (canonicalize_math(pred, True) == canonicalize_math(gt, True))
        exact_cnt += int(ok)
        status = "EXACT" if ok else "DIFF"
        results.append({"idx": i + 1, "file": it["file"], "status": status, "gt": gt, "old_v10": it["v10_pred"], "new_v12": pred})
        print(f"  #{i+1:02d} [{status:5s}] GT: {gt}  ||  V12: {pred}", flush=True)

    pct = round(exact_cnt / n * 100, 2)
    print(f"\n=== V12 5 VISUAL TRICKS COMPLETE ({time.time()-t0:.1f}s) ===")
    print(f"  Unpublished 16 Gold Accuracy: {pct}% ({exact_cnt}/{n})  [Baseline V10 was 68.75% (11/16), V11 single was 75.00% (12/16)]")
    json.dump({"accuracy_pct": pct, "exact": exact_cnt, "total": n, "results": results}, open(OUT_REPORT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
