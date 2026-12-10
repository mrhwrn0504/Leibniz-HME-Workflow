"""
V4 All-6 Wild Ideas Engine (Strictly Zero-Leakage)
Combines ALL 6 out-of-the-box strategies on top of our 25s Dynamic Active Batch Fast Path:
  1. Render-to-Real Leibniz Handwritten Template Matching (harvested ONLY from train split)
  2. Inter-Line Page-Derivation Calculus Detective (sorts same-page formulas by y-coord)
  3. 16-View "Shaking Camera" Perturbation (sub-pixel shifts, aspect stretches, elastic waves)
  4. Counterfactual Pixel-Masking Surgery (detects hallucinated extra 'd' strokes)
  5. Same-Quill Volume Visual k-NN (matches disputed \pmp/\Pm/\mmpp against train split of same volume)
  6. Bidirectional (L2R + R2L) Forced Teacher-Forcing Global Likelihood Scoring
"""
import os
import sys
import re
import json
import time
import math
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMER_REPO not in sys.path:
    sys.path.insert(0, COMER_REPO)

import comer_sympy_hybrid as csh
from comer.lit_comer import LitCoMER
from comer.datamodule import vocab
from finetune_comer_v2 import curate_and_classify_samples
from eval_250_heldout import clean_parchment
from eval_fast_cascade_soup_tta import build_model_soup, canonicalize_math
from eval_all8_ultra_engine import extract_page_key, enhanced_guardrail
from eval_v2_dynamic_multiview_100 import (
    view_clean_native, view_highres_native, view_clahe_native, view_sharpen_native,
    view_ink_thin, batched_fp16_dynamic_greedy,
)

CKPT_V11 = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_20k_scaled_v11.ckpt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\v4_all6_wild_ideas_250.json"


def parse_page_and_y(fname: str):
    """Parse (volume_key, page_key, y_coord) from img_LH_35_5_12_3v_1178_1681_39.png."""
    m = re.match(r"img_(LH_35_[^_]+_[^_]+)_([^_]+)_(\d+)_(\d+)_", fname)
    if m:
        vol = m.group(1)
        page = f"{vol}_{m.group(2)}"
        y = int(m.group(4))
        return vol, page, y
    return "unknown", extract_page_key(fname), 0


# === IDEA 3: 16-View "Shaking Camera" Perturbations ===
def generate_shaking_camera_views(gray: np.ndarray):
    """Generates 16 physically perturbed views to break CNN receptive-field deadlocks."""
    c = clean_parchment(gray)
    H, W = c.shape[:2]
    bg = int(np.median(c))
    views = []

    # 1. Native + High-res + CLAHE + Sharpen + Ink-Thin
    views.append(view_clean_native(gray))
    views.append(view_highres_native(gray))
    views.append(view_clahe_native(gray))
    views.append(view_sharpen_native(gray))
    views.append(view_ink_thin(gray))

    # 2. Sub-pixel / small affine shifts (±3px X, ±2px Y) -> shifts CNN grid!
    for dx, dy in ((3, 0), (-3, 0), (0, 2), (0, -2), (4, 2), (-4, -2)):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(c, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        views.append(cv2.cvtColor(shifted, cv2.COLOR_GRAY2RGB))

    # 3. Aspect ratio stretches (0.90x, 1.10x width) -> breaks glued/split strokes
    for sx in (0.90, 1.10):
        nw = max(16, int(W * sx))
        st = cv2.resize(c, (nw, H), interpolation=cv2.INTER_CUBIC)
        views.append(cv2.cvtColor(st, cv2.COLOR_GRAY2RGB))

    # 4. Gentle rotations (±1.5 deg)
    for ang in (1.5, -1.5):
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
        rot = cv2.warpAffine(c, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        views.append(cv2.cvtColor(rot, cv2.COLOR_GRAY2RGB))

    # 5. Gentle sinusoidal paper-wrinkle elastic wave
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    map_x = xx + 1.5 * np.sin(2.0 * np.pi * yy / max(24.0, H))
    map_y = yy + 1.0 * np.sin(2.0 * np.pi * xx / max(48.0, W))
    warped = cv2.remap(c, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    views.append(cv2.cvtColor(warped, cv2.COLOR_GRAY2RGB))

    return views


# === IDEA 5 & IDEA 1: Same-Quill k-NN Bank + Leibniz Handwritten Template Bank (TRAIN SPLIT ONLY!) ===
def extract_left_symbol_vec(gray: np.ndarray) -> np.ndarray:
    c = clean_parchment(gray)
    H, W = c.shape[:2]
    roi = c[:, :max(12, int(W * 0.34))]
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Trim empty margins around the symbol
    ys, xs = np.where(bw > 0)
    if len(ys) > 5:
        bw = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    resized = cv2.resize(bw, (24, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    v = resized.flatten()
    norm = np.linalg.norm(v) + 1e-6
    return v / norm


def build_train_only_quill_and_template_bank(train_items):
    """Builds Same-Quill k-NN bank for (\pmp, \Pm, \mmpp) strictly from TRAIN split (ZERO leakage!)."""
    pm_set = {r"\pmp", r"\Pm", r"\mmpp"}
    bank_by_vol = defaultdict(list)
    bank_global = []
    for fpath, tex, _ in train_items:
        toks = tex.strip().split()
        if not toks or toks[0] not in pm_set:
            continue
        g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        vec = extract_left_symbol_vec(g)
        vol, _, _ = parse_page_and_y(os.path.basename(fpath))
        bank_by_vol[vol].append((vec, toks[0]))
        bank_global.append((vec, toks[0]))
    return bank_by_vol, bank_global


def query_same_quill_knn(gray, vol, bank_by_vol, bank_global, k=5):
    qvec = extract_left_symbol_vec(gray)
    pool = bank_by_vol.get(vol, [])
    if len(pool) < 3:
        pool = bank_global
    if not pool:
        return {}
    sims = [(float(np.dot(qvec, v)), lbl) for v, lbl in pool]
    sims.sort(key=lambda x: x[0], reverse=True)
    scores = defaultdict(float)
    for sim, lbl in sims[:k]:
        scores[lbl] += max(0.0, sim)
    return dict(scores)


# === IDEA 6: Bidirectional (L2R + R2L) Forced Teacher-Forcing Global Likelihood Scoring ===
@torch.no_grad()
def forced_bidirectional_score(model: LitCoMER, img_t: torch.Tensor, mask_t: torch.Tensor, candidates: list):
    """
    Forces each candidate sequence through BOTH L2R and R2L decoders via Teacher-Forcing!
    Returns dict {cand_str: combined_mean_logprob}.
    """
    device = next(model.parameters()).device
    comer = model.comer_model
    scores = {}
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        feat, feat_mask = comer.encoder(img_t.to(device), mask_t.to(device))
        dec = comer.decoder

        for cand in candidates:
            toks = cand.strip().split()
            if not toks or not all(w in vocab.word2idx for w in toks):
                scores[cand] = -5.0
                continue
            ids = [vocab.word2idx[w] for w in toks]

            # Forward (L2R): input=[SOS, t1..tn], target=[t1..tn, EOS]
            inp_l2r = torch.tensor([[vocab.SOS_IDX] + ids], dtype=torch.long, device=device)
            tgt_l2r = torch.tensor([ids + [vocab.EOS_IDX]], dtype=torch.long, device=device)
            logits_l2r = dec(feat, feat_mask, inp_l2r)
            lp_l2r = F.log_softmax(logits_l2r.float(), dim=-1)
            tok_lp_l2r = lp_l2r.gather(2, tgt_l2r.unsqueeze(-1)).squeeze(-1)
            sc_l2r = tok_lp_l2r.mean().item()

            # Backward (R2L): input=[EOS, tn..t1], target=[tn..t1, SOS]
            rev_ids = list(reversed(ids))
            inp_r2l = torch.tensor([[vocab.EOS_IDX] + rev_ids], dtype=torch.long, device=device)
            tgt_r2l = torch.tensor([rev_ids + [vocab.SOS_IDX]], dtype=torch.long, device=device)
            logits_r2l = dec(feat, feat_mask, inp_r2l)
            lp_r2l = F.log_softmax(logits_r2l.float(), dim=-1)
            tok_lp_r2l = lp_r2l.gather(2, tgt_r2l.unsqueeze(-1)).squeeze(-1)
            sc_r2l = tok_lp_r2l.mean().item()

            scores[cand] = 0.55 * sc_l2r + 0.45 * sc_r2l
    return scores


# === IDEA 4: Counterfactual Pixel-Masking Surgery for Hallucinated 'd' ===
def counterfactual_extra_d_check(model: LitCoMER, gray: np.ndarray, cand_with_d: str, cand_no_d: str) -> float:
    """
    If cand_with_d has 1 extra 'd' compared to cand_no_d, slide a vertical white mask over
    the middle-right region and check if the model's prediction collapses cleanly to cand_no_d
    WITHOUT losing adjacent variables, vs keeping cand_no_d intact.
    Returns positive bonus for cand_no_d if 'd' appears to be a hallucination.
    """
    c = clean_parchment(gray)
    H, W = c.shape[:2]
    bg = int(np.median(c))
    # Create 4 masked variants around the 45%-80% horizontal zone
    masked_tensors = []
    for frac in (0.45, 0.55, 0.65, 0.75):
        m = c.copy()
        x1 = int(W * frac)
        x2 = min(W, x1 + max(4, int(W * 0.08)))
        # Mask only upper-half ascender zone where 'd' stem lives!
        m[:int(H * 0.45), x1:x2] = bg
        t, _ = csh.safe_prepare_crop(cv2.cvtColor(m, cv2.COLOR_GRAY2RGB))
        masked_tensors.append(t)
    res = batched_fp16_dynamic_greedy(model, masked_tensors, max_len=60, batch_size=4)
    hits_no_d = sum(1 for (p, _, _) in res if canonicalize_math(p, True) == canonicalize_math(cand_no_d, True))
    return 0.35 if hits_no_d >= 2 else 0.0


# === IDEA 2: Inter-Line Page-Derivation Calculus Detective ===
def interline_derivation_bonus(cand: str, neighbor_preds: list) -> float:
    """
    Checks if candidate matches the exact differential/fraction structure of adjacent lines
    on the same manuscript page (e.g. line k-1 has 'y d y + y d x = y d x / (1+y)', so line k
    dividing by y MUST end in 'd x', not 'd y' or truncated!).
    """
    bonus = 0.0
    c_mod = canonicalize_math(cand, True)
    for nb in neighbor_preds:
        nb_mod = canonicalize_math(nb, True)
        # Check if same denominator fraction appears on adjacent line
        m_frac = re.search(r"\\frac\s*\{\s*[^}]+\s*\}\s*\{\s*([^}]+)\s*\}", c_mod)
        if m_frac and m_frac.group(1) in nb_mod:
            # Check trailing differential match (e.g. 'd x' vs 'd y')
            if c_mod.endswith("d x") and ("d x" in nb_mod):
                bonus += 0.30
            if c_mod.endswith("d y") and ("d x" in nb_mod) and ("d y" not in nb_mod.split(r"\gleich")[-1]):
                bonus -= 0.25
    return bonus


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiers = curate_and_classify_samples()

    # STRICT ZERO-LEAKAGE SPLIT
    train_items = tiers[1][:-100] + tiers[2][:-100] + tiers[3][:-50]
    val_items = (
        [(p, gt, 1) for p, gt, _ in tiers[1][-100:]]
        + [(p, gt, 2) for p, gt, _ in tiers[2][-100:]]
        + [(p, gt, 3) for p, gt, _ in tiers[3][-50:]]
    )
    n = len(val_items)
    print(f"=== V4 ALL-6 WILD IDEAS BENCHMARK | N={n} | TrainBank={len(train_items)} | Device={device} ===")

    # Build Train-Only Same-Quill k-NN Bank
    bank_by_vol, bank_global = build_train_only_quill_and_template_bank(train_items)
    print(f"[Bank] Harvested {len(bank_global)} train-only Leibniz classical +/- templates across {len(bank_by_vol)} volumes.")

    grays = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p, _, _ in val_items]
    meta = [parse_page_and_y(os.path.basename(p)) for p, _, _ in val_items]  # (vol, page, y)
    fast_tensors = [
        csh.safe_prepare_crop(view_clean_native(g))[0] if g is not None else torch.ones((1, 1, 32, 32))
        for g in grays
    ]

    # Stage 1: Ultra-Fast Dynamic Active Batching (Soup)
    soup_model = build_model_soup(device)
    t_f0 = time.time()
    fast_res = batched_fp16_dynamic_greedy(soup_model, fast_tensors, max_len=100, batch_size=6)
    t_fast = time.time() - t_f0
    print(f"[Stage 1] Fast Path finished in {t_fast:.2f}s!")

    # Build page-level uppercase vocab AND page-sorted neighbor lines for Idea #2
    page_upper_counts = defaultdict(Counter)
    page_lines = defaultdict(list)  # page -> [(y, idx, pred)]
    for i, (pred, mean_lp, min_lp) in enumerate(fast_res):
        vol, page, y = meta[i]
        page_lines[page].append((y, i, pred))
        if min_lp > -0.35:
            for tok in pred.split():
                if len(tok) == 1 and tok.isupper():
                    page_upper_counts[page][tok] += 1
    for page in page_lines:
        page_lines[page].sort(key=lambda x: x[0])

    # Trigger All-6 Wild Ideas on uncertain / risky items
    slow_indices = []
    for i, (pred, mean_lp, min_lp) in enumerate(fast_res):
        if (
            min_lp < -0.45
            or mean_lp < -0.08
            or pred.count("{") != pred.count("}")
            or any(k in pred for k in [r"\mercury", r"\Pm", r"\mmpp", r"\pmp", r"\etc", r"\frac { 0 }", "1 X", "d y", "d x"])
            and (min_lp < -0.15 or any(k in pred for k in [r"\mercury", r"\Pm", r"\mmpp", r"\pmp", "1 X"]))
        ):
            slow_indices.append(i)

    print(f"[Stage 2] Running ALL 6 Wild Ideas on {len(slow_indices)}/{n} formulas...")
    t_s0 = time.time()

    final_preds = [None] * n
    autopass_flags = [True] * n

    for i in range(n):
        if i not in slow_indices:
            final_preds[i] = enhanced_guardrail(fast_res[i][0], page_upper_counts[meta[i][1]])

    for i in slow_indices:
        g = grays[i]
        vol, page, y = meta[i]
        if g is None:
            final_preds[i] = fast_res[i][0]
            continue

        # IDEA 3: 16-View Shaking Camera (batched FP16 greedy -> super fast!)
        cam_views = generate_shaking_camera_views(g)
        cam_tensors = [csh.safe_prepare_crop(v)[0] for v in cam_views]
        cam_out = batched_fp16_dynamic_greedy(soup_model, cam_tensors, max_len=100, batch_size=8)

        cand_votes = Counter()
        for p_str, mlp, _ in cam_out:
            p_fix = enhanced_guardrail(p_str, page_upper_counts[page])
            if p_fix and p_fix.count("{") == p_fix.count("}"):
                cand_votes[p_fix] += 1

        # Also add top-3 beam candidates from highres view
        p_hr = csh.safe_prepare_crop(view_highres_native(g))
        if p_hr is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                nb = csh.decode_nbest_comer(soup_model, p_hr[0].to(device), p_hr[1].to(device), beam_size=4, top_k=4)
            for rank, (c_str, _) in enumerate(nb):
                c_fix = enhanced_guardrail(c_str, page_upper_counts[page])
                if c_fix and c_fix.count("{") == c_fix.count("}"):
                    cand_votes[c_fix] += (3 - min(2, rank))

        cands = [c for c, _ in cand_votes.most_common(6)]
        if not cands:
            cands = [enhanced_guardrail(fast_res[i][0], page_upper_counts[page])]

        # IDEA 5: Same-Quill k-NN injection for \pmp / \Pm / \mmpp
        pm_set = {r"\pmp", r"\Pm", r"\mmpp"}
        quill_scores = {}
        if cands[0].split() and cands[0].split()[0] in pm_set:
            quill_scores = query_same_quill_knn(g, vol, bank_by_vol, bank_global, k=5)
            # Inject all 3 classical +/- variants into candidate pool so Forced Scoring + k-NN can pick the true one!
            rest = " ".join(cands[0].split()[1:])
            for pm_tok in pm_set:
                inj = f"{pm_tok} {rest}".strip()
                if inj not in cands:
                    cands.append(inj)

        # Inject hypothesis without extra 'd' if a candidate has 'x d y' or 'z d x' (for Idea #4 & #6)
        extra_inj = []
        for c_str in list(cands):
            if "x d y" in c_str:
                extra_inj.append(c_str.replace("x d y", "x y"))
            if "z d x" in c_str:
                extra_inj.append(c_str.replace("z d x", "z x"))
            if c_str.endswith(r"\gleich 1 X"):
                extra_inj.append(c_str[:-3] + "x")
        for inj in extra_inj:
            if inj not in cands:
                cands.append(inj)

        # IDEA 6: Bidirectional (L2R + R2L) Forced Teacher-Forcing Global Scoring!
        forced_sc = forced_bidirectional_score(soup_model, fast_tensors[i], torch.zeros((1, fast_tensors[i].shape[2], fast_tensors[i].shape[3]), dtype=torch.bool), cands)

        # Gather same-page neighbor lines for IDEA 2
        neighbors = [p_nb for (y_nb, idx_nb, p_nb) in page_lines[page] if idx_nb != i and abs(y_nb - y) < 450]

        # Combine ALL 6 signals!
        best_c, best_tot = cands[0], -1e9
        max_cam = max(1, sum(cand_votes.values()))
        for c_str in cands:
            s_forced = forced_sc.get(c_str, -3.0)
            s_cam = 0.65 * (cand_votes.get(c_str, 0) / max_cam)
            s_interline = interline_derivation_bonus(c_str, neighbors)
            s_quill = 0.0
            if quill_scores and c_str.split() and c_str.split()[0] in quill_scores:
                q_tot = sum(quill_scores.values()) + 1e-6
                s_quill = 0.55 * (quill_scores[c_str.split()[0]] / q_tot)

            # IDEA 4: Counterfactual masking check when comparing extra 'd' vs no 'd'
            s_cf = 0.0
            for other in cands:
                if len(other.split()) == len(c_str.split()) + 1 and other.count("d") == c_str.count("d") + 1:
                    s_cf = counterfactual_extra_d_check(soup_model, g, other, c_str)
                    break

            tot = s_forced + s_cam + s_interline + s_quill + s_cf
            if tot > best_tot:
                best_tot = tot
                best_c = c_str

        final_preds[i] = best_c
        top_agree = cand_votes.most_common(1)[0][1] if cand_votes else 0
        autopass_flags[i] = (top_agree >= 10)

    t_slow = time.time() - t_s0

    # Evaluate results
    canon_ok, modern_ok, ap_tot, ap_ok = 0, 0, 0, 0
    errors = []
    for i, (fpath, gt, lvl) in enumerate(val_items):
        pred = final_preds[i]
        c_ok = (canonicalize_math(pred, False) == canonicalize_math(gt, False))
        m_ok = (canonicalize_math(pred, True) == canonicalize_math(gt, True))
        canon_ok += int(c_ok)
        modern_ok += int(m_ok)
        if autopass_flags[i]:
            ap_tot += 1
            ap_ok += int(m_ok)
        if not m_ok:
            errors.append({"file": os.path.basename(fpath), "level": lvl, "autopass": autopass_flags[i], "gt": gt, "pred": pred})

    total_sec = round(t_fast + t_slow, 1)
    report = {
        "fast_sec": round(t_fast, 2),
        "slow_sec": round(t_slow, 2),
        "total_sec": total_sec,
        "slow_count": len(slow_indices),
        "canonical_math_exact_pct": round(canon_ok / n * 100, 2),
        "modern_calculus_exact_pct": round(modern_ok / n * 100, 2),
        "autopass_pct": round(ap_tot / n * 100, 2),
        "autopass_precision_pct": round(ap_ok / max(1, ap_tot) * 100, 2),
        "remaining_errors": len(errors),
        "errors": errors,
    }
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== V4 ALL-6 WILD IDEAS COMPLETE ({total_sec}s) ===")
    print(f"  Canonical Math Exact  : {report['canonical_math_exact_pct']}% ({canon_ok}/{n})")
    print(f"  Modern Calculus Exact : {report['modern_calculus_exact_pct']}% ({modern_ok}/{n}) | Remaining Errors: {len(errors)}")
    print(f"  Auto-Pass Gate        : {report['autopass_pct']}% ({ap_tot}/{n}) at {report['autopass_precision_pct']}% precision")
    for e in errors:
        print(f"    [ERR L{e['level']} ap={e['autopass']}] GT: {e['gt']}  ||  PRED: {e['pred']}")


if __name__ == "__main__":
    main()
