"""
Fast-Slow Cascaded Model Soup + Adaptive 3-View TTA + Geometric/Calculus Guardrail
- Merges 3 top Loop=2 checkpoints in memory (Model Soup: 1x inference cost)
- Fast Path: 1 view, beam=2 -> immediately accepts high-confidence formulas
- Slow Path: only uncertain / high-risk formulas trigger 3-view TTA (clean + CLAHE + unsharp) + beam=4 voting
- Deterministic Geometric/Calculus Guardrail: fixes geometric point labels (S vs \int, I vs 1)
"""
import os
import sys
import re
import json
import time
import math
from collections import defaultdict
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
from finetune_comer_v2 import curate_and_classify_samples
from eval_250_heldout import clean_parchment, levenshtein_tokens

SOUP_CKPTS = [
    (r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\latest_champion_autonomous.ckpt", 0.50),
    (r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_loop2_c03.ckpt", 0.25),
    (r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_loop2_c10.ckpt", 0.25),
]
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\fast_cascade_soup_tta_250.json"


def build_model_soup(device):
    import gc
    base_model = LitCoMER.load_from_checkpoint(SOUP_CKPTS[0][0], map_location="cpu", ckpt_path=None)
    if hasattr(base_model, "set_num_loops"):
        base_model.set_num_loops(2)
    merged_sd = {k: v.float() * SOUP_CKPTS[0][1] for k, v in base_model.state_dict().items()}
    for ckpt_path, w in SOUP_CKPTS[1:]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        for k in merged_sd:
            if k in sd and merged_sd[k].shape == sd[k].shape:
                merged_sd[k] += sd[k].float() * w
        del sd, ck
        gc.collect()
    # Restore original dtypes
    orig_sd = base_model.state_dict()
    for k in orig_sd:
        merged_sd[k] = merged_sd[k].to(orig_sd[k].dtype)
    base_model.load_state_dict(merged_sd, strict=False)
    del merged_sd, orig_sd
    gc.collect()
    return base_model.eval().to(device)


def view_clean(gray):
    return cv2.cvtColor(clean_parchment(gray), cv2.COLOR_GRAY2RGB)


def view_clahe(gray):
    cl = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(clean_parchment(gray))
    return cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB)


def view_sharpen(gray):
    c = clean_parchment(gray)
    blur = cv2.GaussianBlur(c, (0, 0), 1.5)
    sharp = cv2.addWeighted(c, 1.45, blur, -0.45, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)


def geometric_and_calculus_fix(latex: str) -> str:
    """Deterministic zero-hallucination post-processor for geometric point labels & LaTeX syntax."""
    s = re.sub(r"^(?:\\etc\s+)+", "", latex).strip() or latex
    s = re.sub(r"\{\s*\\int\s*\}", r"\\int", s)
    toks = s.split()
    if not toks:
        return s

    # Detect geometric point sequence: short (<=5 tokens), no differentials/operators/fractions
    has_calc = any(t in toks for t in ["d", "+", "-", "=", r"\gleich", r"\frac", r"\sqrt", r"\surd", ":", "^", "_"])
    if not has_calc and len(toks) <= 5:
        upper_count = sum(1 for t in toks if len(t) == 1 and t.isupper())
        if upper_count >= 1:
            fixed = []
            for idx, t in enumerate(toks):
                # Standalone \int in a geometric point label (no dx/dy) is capital S
                if t == r"\int":
                    fixed.append("S")
                # '1' sandwiched between uppercase geometric letters is capital I
                elif t == "1" and idx > 0 and idx + 1 < len(toks) and toks[idx - 1].isupper() and toks[idx + 1].isupper():
                    fixed.append("I")
                # Lowercase 'x' in an all-uppercase geometric point label (e.g. "x \int" -> "X S", "\int V x" -> "S V X")
                elif t == "x" and (r"\int" in toks or upper_count >= 2):
                    fixed.append("X")
                else:
                    fixed.append(t)
            toks = fixed
    return " ".join(toks)


def canonicalize_math(s: str, modern_dx: bool = False) -> str:
    s = re.sub(r"\{\s*\\int\s*\}", r"\\int", s)
    s = re.sub(r"\^\s*\{\s*([A-Za-z0-9])\s*\}", r"^ \1", s)
    s = re.sub(r"_\s*\{\s*([A-Za-z0-9])\s*\}", r"_ \1", s)
    s = re.sub(r"\\surd\s*\{\s*([A-Za-z0-9])\s*\}", r"\\surd \1", s)
    if modern_dx:
        s = re.sub(r"d\s+\\overline\s*\{\s*([a-zA-Z])\s*\}", r"d \1", s)
    return " ".join(s.split())


def is_uncertain_or_risky(pred: str, score: float) -> bool:
    if score < -0.10:
        return True
    if pred.count("{") != pred.count("}"):
        return True
    if any(k in pred for k in [r"\mercury", r"\Pm", r"\etc", r"\frac { 0 }"]):
        return True
    return False


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiers = curate_and_classify_samples()
    val_items = (
        [(p, gt, 1) for p, gt, _ in tiers[1][-100:]]
        + [(p, gt, 2) for p, gt, _ in tiers[2][-100:]]
        + [(p, gt, 3) for p, gt, _ in tiers[3][-50:]]
    )
    n = len(val_items)
    print(f"=== FAST CASCADE SOUP + ADAPTIVE 3-VIEW TTA | N={n} | Device={device} ===")
    model = build_model_soup(device)

    strict_ok = 0
    canon_ok = 0
    modern_ok = 0
    slow_path_count = 0
    errors = []

    for i, (fpath, gt, lvl) in enumerate(val_items):
        gray = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        # Fast path: single clean view, beam=2
        prep = csh.safe_prepare_crop(view_clean(gray))
        if prep is None:
            continue
        img_t, mask_t = prep
        with torch.no_grad():
            nbest = csh.decode_nbest_comer(model, img_t.to(device), mask_t.to(device), beam_size=2, top_k=2)

        raw_pred = nbest[0][0] if nbest else ""
        raw_sc = float(nbest[0][1]) if nbest else -5.0

        if is_uncertain_or_risky(raw_pred, raw_sc):
            slow_path_count += 1
            votes = defaultdict(float)
            for v_fn, vw in ((view_clean, 1.2), (view_clahe, 0.9), (view_sharpen, 0.9)):
                p_v = csh.safe_prepare_crop(v_fn(gray))
                if p_v is None:
                    continue
                with torch.no_grad():
                    nb = csh.decode_nbest_comer(model, p_v[0].to(device), p_v[1].to(device), beam_size=4, top_k=3)
                for rank, (cand, sc) in enumerate(nb):
                    c_fix = geometric_and_calculus_fix(cand)
                    if c_fix.count("{") != c_fix.count("}"):
                        continue
                    votes[c_fix] += (vw / (1.0 + 0.8 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))
            pred = max(votes.items(), key=lambda kv: kv[1])[0] if votes else geometric_and_calculus_fix(raw_pred)
        else:
            pred = geometric_and_calculus_fix(raw_pred)

        if levenshtein_tokens(pred, gt) == 0:
            strict_ok += 1
        if canonicalize_math(pred, False) == canonicalize_math(gt, False):
            canon_ok += 1
        if canonicalize_math(pred, True) == canonicalize_math(gt, True):
            modern_ok += 1
        else:
            errors.append({"file": os.path.basename(fpath), "level": lvl, "gt": gt, "pred": pred})

    elapsed = round(time.time() - t0, 1)
    report = {
        "elapsed_sec": elapsed,
        "speedup_vs_4model_1314s": round(1314.0 / max(1.0, elapsed), 2),
        "slow_path_triggered": slow_path_count,
        "slow_path_pct": round(slow_path_count / n * 100, 2),
        "strict_exact_pct": round(strict_ok / n * 100, 2),
        "canonical_math_exact_pct": round(canon_ok / n * 100, 2),
        "modern_calculus_exact_pct": round(modern_ok / n * 100, 2),
        "remaining_real_errors": len(errors),
        "errors": errors,
    }
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== FAST CASCADE SOUP + TTA COMPLETE ({elapsed}s | {report['speedup_vs_4model_1314s']}x faster) ===")
    print(f"Slow-Path TTA Triggered : {slow_path_count}/{n} ({report['slow_path_pct']}%)")
    print(f"Strict Exact            : {report['strict_exact_pct']}% ({strict_ok}/{n})")
    print(f"Canonical Math Exact    : {report['canonical_math_exact_pct']}% ({canon_ok}/{n})")
    print(f"Modern Calculus Exact   : {report['modern_calculus_exact_pct']}% ({modern_ok}/{n})")
    print(f"Remaining Real Errors   : {len(errors)} / {n}")


if __name__ == "__main__":
    main()
