"""
True Dual-Brain + 5-Breakthrough Ensemble Benchmark:
  - Brain A1: Upgraded CoMER V12 (HME100K + CROHME + Leibniz + Border-Bleed Aug)
  - Brain A2: Leibniz Specialist Soup (17th-century specialist)
  - Brain B : Brand-New Non-Transformer Brain B v3 Complete
              (2D Axial Linear-Scan + CAN Symbol Counter + 2D Structural Floor + Bidirectional L2R/R2L + Grammar FSM)
  - Closed-Loop Visual Mirror ("画回去照镜子反向比轮廓"): Render-and-Compare tie-breaker when brains disagree!
Evaluates solo Brain A1, solo Brain B v3, and the full Dual-Brain Cascade across ALL 3 independent benchmarks:
  1. Brand-New Unpublished LH 35 16 Teacher-Audited Formulas
  2. Official CROHME-2019 Test (250 brand-new modern handwritten math formulas)
  3. Official Leibniz-HME 250 Zero-Leak Held-Out Formulas
"""
import os
import sys
import json
import time
import math
import random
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
from comer.datamodule import vocab
from finetune_comer_v2 import curate_and_classify_samples
from eval_fast_cascade_soup_tta import build_model_soup, canonicalize_math
from eval_250_heldout import clean_parchment
from eval_all8_ultra_engine import enhanced_guardrail
from eval_v12_5visual_tricks_unseen16 import (
    view_purified_clean,
    view_magnifier_crisp,
    view_ink_skeleton,
    find_mid_whitespace_split,
    has_internal_fraction_bar,
)
from leibniz_5layer_verifier import (
    purify_border_bleed,
    erase_solid_ink_blots,
    erase_horizontal_strikethrough,
    erase_tilted_strikethrough_deep,
)
import re
from difflib import SequenceMatcher
from leibniz_math_structure_tools import (
    MathGrammarFSM,
    extract_handwritten_ink_mask,
    visual_mirror_score,
    compute_symbol_count_vector,
)
from v11_public_crohme_leibniz_train import extract_crohme_split, CROHME_DIR, UNPUB_16_GOLD
from leibniz_linear_scan_brain_b import LeibnizLinearScanNet, make_dual_stream_input

CROHME_TEST_MANIFEST = r"E:\Leibniz_Public_Datasets\crohme_full\crohme_clean_test2019.json"
BATCH2_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_batch2.json"
CKPT_V12 = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v12_hme100k_champion.ckpt"
CKPT_BRAIN_B = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\brain_b_v5_focal.pt"
CKPT_BRAIN_B_V4 = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\brain_b_v4_mathwriting.pt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\dual_brain_v5_quad_benchmark_report.json"


def prep_brain_b_single(gray, device, max_h=136, max_w=720, purify=True, magnify=1.0):
    g = purify_border_bleed(gray) if purify else gray
    if purify:
        g, _ = erase_solid_ink_blots(g)
    if magnify > 1.01 and g.shape[0] < 96 and g.shape[1] < 520:
        g = cv2.resize(g, (int(g.shape[1] * magnify), int(g.shape[0] * magnify)), interpolation=cv2.INTER_CUBIC)
    elif magnify < 0.99 and g.shape[0] > 96:
        g = cv2.resize(g, (max(16, int(g.shape[1] * magnify)), max(16, int(g.shape[0] * magnify))), interpolation=cv2.INTER_AREA)
    h, w = g.shape[:2]
    scale = min(1.0, max_h / max(1, h), max_w / max(1, w))
    if scale < 1.0:
        g = cv2.resize(g, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    arr2 = make_dual_stream_input(g, augment_bleed=False)
    _, ch, cw = arr2.shape
    ph = max(24, ((ch + 7) // 8) * 8)
    pw = max(24, ((cw + 7) // 8) * 8)
    b_img = torch.ones((1, 2, ph, pw), dtype=torch.float32, device=device)
    f_mask = torch.ones((1, ph // 8, pw // 8), dtype=torch.bool, device=device)
    b_img[0, :, :ch, :cw] = torch.from_numpy(arr2).to(device)
    f_mask[0, :max(1, (ch + 7) // 8), :max(1, (cw + 7) // 8)] = False
    return b_img, f_mask


def refine_overline_span_via_mirror(gray_crop, pred: str) -> str:
    """
    If prediction has 'X \\overline { Y }' (single letter before \\overline), test its twin
    '\\overline { X Y }' against the physical ink silhouette using Visual Mirror!
    Preserves Leibniz differential notation 'd \\overline { x/y/z }' (never merges differential 'd'!).
    """
    toks = pred.strip().split()
    cands = [pred]
    for i in range(len(toks) - 4):
        # Pattern: single_letter \overline { inner ... }
        if len(toks[i]) == 1 and toks[i].isalpha() and toks[i + 1] == r"\overline" and toks[i + 2] == "{":
            depth = 0
            close_idx = -1
            for j in range(i + 2, len(toks)):
                if toks[j] == "{":
                    depth += 1
                elif toks[j] == "}":
                    depth -= 1
                    if depth == 0:
                        close_idx = j
                        break
            if close_idx > i + 3 and (close_idx - (i + 3)) <= 3:
                inner = toks[i + 3:close_idx]
                # Never merge Leibniz differential operator 'd' into \overline{x/y/z} (e.g. d \overline{x})
                if toks[i] == "d" and len(inner) == 1 and inner[0] in ("x", "y", "z", "v", "w", "t", "u"):
                    continue
                twin = toks[:i] + [r"\overline", "{", toks[i]] + inner + ["}"] + toks[close_idx + 1:]
                cands.append(" ".join(twin))
    if len(cands) <= 1:
        return pred
    orig_ink = extract_handwritten_ink_mask(gray_crop)
    base_sc = visual_mirror_score(gray_crop, cands[0], orig_ink_cache=orig_ink)
    best_cand, best_sc = cands[0], base_sc
    for tw in cands[1:]:
        sc = visual_mirror_score(gray_crop, tw, orig_ink_cache=orig_ink)
        if sc > best_sc + 0.008:
            best_cand, best_sc = tw, sc
    return best_cand


def refine_colon_via_mirror(gray_crop, pred: str) -> str:
    """
    For classical proportion formulas already containing ': :', checks whether any single ' : '
    is actually a 4-dot ': :' physically using Visual Mirror silhouette comparison.
    """
    if ": :" not in pred or " : " not in pred:
        return pred
    toks = pred.strip().split()
    cands = [pred]
    for i in range(1, len(toks) - 1):
        if toks[i] == ":" and toks[i - 1] != ":" and toks[i + 1] != ":":
            cands.append(" ".join(toks[:i] + [":", ":"] + toks[i + 1:]))
    if len(cands) <= 1:
        return pred
    orig_ink = extract_handwritten_ink_mask(gray_crop)
    best_cand = cands[0]
    best_sc = visual_mirror_score(gray_crop, best_cand, orig_ink_cache=orig_ink)
    for tw in cands[1:]:
        sc = visual_mirror_score(gray_crop, tw, orig_ink_cache=orig_ink)
        if sc > best_sc + 0.003:
            best_cand, best_sc = tw, sc
    return best_cand


def is_leibniz_style(a1_top: str, b_top: str, paper_med: float = 180.0) -> bool:
    s = f"{a1_top} {b_top}"
    if any(m in s for m in (r"\sin", r"\cos", r"\tan", r"\log", r"\lim", r"\sum", r"\infty", r"\theta", r"\alpha", r"\beta", r"\pi")):
        return False
    if paper_med < 235.0:
        return True
    if any(k in s for k in (r"\gleich", r"\mal", r"\overline", r"\wurzela", r"\salpetera", r"\comma", ": :")):
        return True
    toks = a1_top.split()
    if 1 <= len(toks) <= 9 and all(len(t) == 1 or t in (":", ",", ".", r"\Theta") for t in toks) and any(t[:1].isupper() for t in toks):
        return True
    return False


def trim_left_edge_gap(sub_gray: np.ndarray) -> np.ndarray:
    """If a blot-split left chunk starts with clipped border ink ending at a mid-band gap in [12%..27%], trim it."""
    H, W = sub_gray.shape[:2]
    if W < 120:
        return sub_gray
    p = clean_parchment(sub_gray)
    _, bw = cv2.threshold(p, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if not bw[:, :6].any():
        return sub_gray
    col = (bw[int(H * 0.28):int(H * 0.65), :] > 0).sum(axis=0)
    x_lo, x_hi = int(W * 0.12), int(W * 0.27)
    zero_xs = np.where(col[x_lo:x_hi] == 0)[0]
    if len(zero_xs) >= 4:
        return sub_gray[:, x_lo + int(zero_xs[-1]):]
    return sub_gray


def run_benchmark(name, items, brain_a1, brain_a2, brain_b, device, fsm, verbose_diff=False, brain_b3=None):
    t0 = time.time()
    n = len(items)
    a1_mod, b_mod, ens_canon, ens_mod = 0, 0, 0, 0
    agreed_total, agreed_ok = 0, 0
    details = []

    for idx, (fpath, gt) in enumerate(items):
        g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((32, 64), 225, dtype=np.uint8)

        paper_med = float(np.median(g))
        g_raw_clean, blot_xs = erase_solid_ink_blots(g)
        g_clean_blot, blot_xs_p = erase_solid_ink_blots(purify_border_bleed(g))
        if not blot_xs and blot_xs_p:
            blot_xs = blot_xs_p
        if paper_med < 242.0:
            g_raw_clean, strike_raw = erase_horizontal_strikethrough(g_raw_clean)
            g_clean_blot, strike_erased = erase_horizontal_strikethrough(g_clean_blot)
            strike_erased = strike_erased or strike_raw
        else:
            strike_erased = False
        # Stage 1: Fast Dual-Brain Cross-Check (Raw non-destructive A1 & A2 on parchment + Brain B v5 Bidirectional)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            p_a1 = csh.safe_prepare_crop(cv2.cvtColor(clean_parchment(g_raw_clean), cv2.COLOR_GRAY2RGB))
            nb_a1 = csh.decode_nbest_comer(brain_a1, p_a1[0].to(device), p_a1[1].to(device), beam_size=3, top_k=3, grammar_fsm=fsm) if p_a1 is not None else []
            a1_top = enhanced_guardrail(nb_a1[0][0]) if nb_a1 else ""
            a1_sc = float(nb_a1[0][1]) if nb_a1 else -5.0

            nb_a2, a2_top, a2_sc = [], "", -5.0
            if paper_med < 235.0 and p_a1 is not None:
                nb_a2 = csh.decode_nbest_comer(brain_a2, p_a1[0].to(device), p_a1[1].to(device), beam_size=3, top_k=3, grammar_fsm=fsm)
                a2_top = enhanced_guardrail(nb_a2[0][0]) if nb_a2 else ""
                a2_sc = float(nb_a2[0][1]) if nb_a2 else -5.0

            b_img, f_mask = prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=1.0)
            nb_b, pred_counts_np = brain_b.bidirectional_beam_decode_single(b_img, f_mask, beam_size=4, max_len=85, fsm=fsm)
            nb_b = nb_b[:4]
            b_top = enhanced_guardrail(nb_b[0][0]) if nb_b else ""

        a1_ok = (canonicalize_math(a1_top, True) == canonicalize_math(gt, True))
        b_ok = (canonicalize_math(b_top, True) == canonicalize_math(gt, True))
        a1_mod += int(a1_ok)
        b_mod += int(b_ok)

        # Dual-Brain High-Precision Agreement Shortcut (bypass when blot-split, strike-through, or missed fraction bar)
        has_bar = has_internal_fraction_bar(g_clean_blot)
        ab_agree = (a1_top and b_top and canonicalize_math(a1_top, True) == canonicalize_math(b_top, True))
        a2_tok_sc = a2_sc / max(1, len(a2_top.split()))
        a1_tok_sc = a1_sc / max(1, len(a1_top.split()))
        a12_agree = (
            paper_med < 235.0
            and a1_top
            and a2_top
            and canonicalize_math(a1_top, True) == canonicalize_math(a2_top, True)
            and a2_tok_sc > -0.10
            and a1_tok_sc > -0.12
        )
        a2b_agree = (
            paper_med < 235.0
            and a2_top
            and b_top
            and canonicalize_math(a2_top, True) == canonicalize_math(b_top, True)
            and a2_tok_sc > -0.12
        )
        shortcut_pred = a2_top if (a12_agree or a2b_agree) else a1_top
        missed_frac = (has_bar and r"\frac" not in shortcut_pred)
        syntax_ok = bool(
            shortcut_pred
            and shortcut_pred.count("{") == shortcut_pred.count("}")
            and shortcut_pred.count("(") == shortcut_pred.count(")")
        )
        # On parchment, only let A2 override independent A1==B5 agreement when A2 spots Leibniz-specific symbols/punctuation!
        a2_has_special = bool(
            a2_top and (
                any(tok in a2_top for tok in (r"\mal", r"\gleich", r"\Pm", r"\pmp", r"\comma", r"\zaehlstu", r"\umrahm"))
                or a2_top.endswith(" .")
            )
        )
        ab_ok = ab_agree and (paper_med >= 235.0 or not a2_has_special or a2_tok_sc <= -0.18)
        if not blot_xs and not strike_erased and not missed_frac and syntax_ok and (a12_agree or a2b_agree or ab_ok):
            pred = shortcut_pred
            agreed_total += 1
            if canonicalize_math(pred, True) == canonicalize_math(gt, True):
                agreed_ok += 1
        else:
            # Stage 2: Disagreement -> Deep Multi-Angle Dual-Brain Panel + Blot-Gap Splitter + Visual Mirror!
            votes = defaultdict(float)
            a2_confident = (paper_med < 235.0 and a2_top and a2_tok_sc > -0.22)

            def add_vote(cand, sc, weight, rank=0):
                c_fix = enhanced_guardrail(cand)
                if not c_fix or c_fix.count("{") != c_fix.count("}") or c_fix.count("(") != c_fix.count(")"):
                    return
                if strike_erased and r"\overline" in c_fix and r"\overline" not in a1_top:
                    return
                bar_bonus = 1.08 if (has_bar and r"\frac" in c_fix) else 1.0
                votes[c_fix] += (weight * bar_bonus / (1.0 + 0.70 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))

            for r, (c, s) in enumerate(nb_a1):
                add_vote(c, s, 1.05, r)
            for r, (c, s) in enumerate(nb_b):
                add_vote(c, s, 1.15 if a2_confident else 1.50, r)

            use_a2 = is_leibniz_style(a1_top, b_top, paper_med=paper_med) or (a1_sc > -0.20)
            if use_a2 and nb_a2:
                for r, (c, s) in enumerate(nb_a2):
                    add_vote(c, s, 2.35 if a2_confident else 1.25, r)
            views = [(view_magnifier_crisp(g_clean_blot), 1.05), (view_ink_skeleton(g_clean_blot), 0.75)] if use_a2 else [(view_magnifier_crisp(g_clean_blot), 0.85)]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                a1_w = 0.95 if (use_a2 or a1_sc >= -0.45) else 0.70
                for rgb, vw in views:
                    pv = csh.safe_prepare_crop(rgb)
                    if pv is not None:
                        nb = csh.decode_nbest_comer(brain_a1, pv[0].to(device), pv[1].to(device), beam_size=4, top_k=3, grammar_fsm=fsm)
                        for r, (c, s) in enumerate(nb):
                            add_vote(c, s, a1_w * vw, r)
                if use_a2:
                    for rgb, vw in ((view_magnifier_crisp(g_raw_clean), 1.55 if a2_confident else 1.00),):
                        pv = csh.safe_prepare_crop(rgb)
                        if pv is not None:
                            nb = csh.decode_nbest_comer(brain_a2, pv[0].to(device), pv[1].to(device), beam_size=4, top_k=3, grammar_fsm=fsm)
                            for r, (c, s) in enumerate(nb):
                                add_vote(c, s, 1.35 * vw, r)
                for mag, pw_b in ((1.20 if g_clean_blot.shape[0] < 96 else 0.90, 1.35 if use_a2 else 1.65),):
                    b_img_m, f_mask_m = prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=mag)
                    nb_bm, _ = brain_b.bidirectional_beam_decode_single(b_img_m, f_mask_m, beam_size=4, max_len=85, fsm=fsm)
                    for r, (c, s) in enumerate(nb_bm[:4]):
                        add_vote(c, s, pw_b, r)

                # Grand Council member #4: Brain B v4 (helps wide/modern CROHME or strike/blot cases without double-voting clean Leibniz!)
                if brain_b3 is not None and (not use_a2 or strike_erased or blot_xs):
                    b3_im, b3_fm = prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=1.0)
                    nb_b3, _ = brain_b3.bidirectional_beam_decode_single(b3_im, b3_fm, beam_size=4, max_len=85, fsm=fsm)
                    for r, (c, s) in enumerate(nb_b3[:3]):
                        add_vote(c, s, 1.45 if not use_a2 else 1.15, r)

                # Deep tilted strike-through dual view (only triggered when a full-width strike-through was detected!)
                g_deep, deep_ok = g_clean_blot, False
                if strike_erased:
                    g_deep, deep_ok = erase_tilted_strikethrough_deep(purify_border_bleed(g))
                    if deep_ok:
                        pv_d = csh.safe_prepare_crop(cv2.cvtColor(clean_parchment(g_deep), cv2.COLOR_GRAY2RGB))
                        if pv_d is not None:
                            nb_d = csh.decode_nbest_comer(brain_a1, pv_d[0].to(device), pv_d[1].to(device), beam_size=4, top_k=3, grammar_fsm=fsm)
                            for r, (c, s) in enumerate(nb_d):
                                add_vote(c, s, 1.15, r)
                        bd_im, bd_fm = prep_brain_b_single(g_deep, device, max_h=136, max_w=720, purify=False, magnify=1.0)
                        nb_bd, _ = brain_b.bidirectional_beam_decode_single(bd_im, bd_fm, beam_size=5, max_len=85, fsm=fsm)
                        for r, (c, s) in enumerate(nb_bd[:4]):
                            add_vote(c, s, 1.35, r)

                # Blot-gap multi-chunk splitter (separates crossed-out formulas into clean sub-expressions using A1+B5)
                if blot_xs and g_clean_blot.shape[1] >= 320:
                    cuts = [0] + blot_xs + [g_clean_blot.shape[1]]
                    chunks_b, chunks_a, chunks_mix = [], [], []
                    for ci, (a_x, c_x) in enumerate(zip(cuts[:-1], cuts[1:])):
                        if c_x - a_x < 24:
                            continue
                        sub = purify_border_bleed(g_clean_blot[:, a_x:c_x])
                        if ci == 0:
                            sub = trim_left_edge_gap(sub)
                        bi_s, fm_s = prep_brain_b_single(sub, device, max_h=136, max_w=512, purify=False, magnify=1.2)
                        nb_s, _ = brain_b.bidirectional_beam_decode_single(bi_s, fm_s, beam_size=4, max_len=45, fsm=fsm)
                        sb = nb_s[0][0] if nb_s else ""
                        sa = ""
                        pv_s = csh.safe_prepare_crop(cv2.cvtColor(clean_parchment(sub), cv2.COLOR_GRAY2RGB))
                        if pv_s is not None:
                            nb_sa = csh.decode_nbest_comer(brain_a1, pv_s[0].to(device), pv_s[1].to(device), beam_size=4, top_k=2, grammar_fsm=fsm)
                            if nb_sa:
                                sa = nb_sa[0][0]
                        if sb:
                            chunks_b.append(sb)
                        if sa:
                            chunks_a.append(sa)
                        # Prefer A1 on left chunk when both are valid and B5 has stray comma/sub
                        pick = sa if (ci == 0 and sa and "," not in sa.rstrip(",")) else (sb or sa)
                        if pick:
                            chunks_mix.append(pick)
                    for chs, w_st in ((chunks_b, 1.45), (chunks_a, 1.45), (chunks_mix, 1.85)):
                        if len(chs) >= 2:
                            stitched_b = enhanced_guardrail(" , ".join(s.rstrip(" ,") for s in chs if s).strip())
                            if stitched_b.count("{") == stitched_b.count("}"):
                                votes[stitched_b] += w_st

                sp = find_mid_whitespace_split(g_clean_blot)
                if sp is not None and not blot_xs and not strike_erased:
                    gl, gr = sp
                    gr = purify_border_bleed(gr)
                    gl_crisp = view_magnifier_crisp(gl)
                    gr_crisp = view_magnifier_crisp(gr)
                    pl = csh.safe_prepare_crop(gl_crisp)
                    pr = csh.safe_prepare_crop(gr_crisp)
                    if pl is not None and pr is not None:
                        nbl = csh.decode_nbest_comer(brain_a1, pl[0].to(device), pl[1].to(device), beam_size=3, top_k=2, grammar_fsm=fsm)
                        nbr = csh.decode_nbest_comer(brain_a1, pr[0].to(device), pr[1].to(device), beam_size=3, top_k=2, grammar_fsm=fsm)
                        if nbl and nbr:
                            stitched = enhanced_guardrail(f"{nbl[0][0]} {nbr[0][0]}".strip())
                            if stitched.count("{") == stitched.count("}"):
                                votes[stitched] += 1.10
                    with torch.amp.autocast("cuda", enabled=False):
                        bi_l, fm_l = prep_brain_b_single(cv2.cvtColor(gl_crisp, cv2.COLOR_RGB2GRAY), device, max_h=168, max_w=512, purify=False, magnify=1.0)
                        bi_r, fm_r = prep_brain_b_single(cv2.cvtColor(gr_crisp, cv2.COLOR_RGB2GRAY), device, max_h=168, max_w=512, purify=False, magnify=1.0)
                        nb_bl, _ = brain_b.bidirectional_beam_decode_single(bi_l, fm_l, beam_size=4, max_len=45, fsm=fsm)
                        nb_br, _ = brain_b.bidirectional_beam_decode_single(bi_r, fm_r, beam_size=4, max_len=45, fsm=fsm)
                        if nb_bl and nb_br:
                            for rr, (cr_txt, _) in enumerate(nb_br[:3]):
                                stitched_bb = enhanced_guardrail(f"{nb_bl[0][0]} {cr_txt}".strip())
                                if stitched_bb.count("{") == stitched_bb.count("}"):
                                    bar_mult = 1.15 if (has_bar and r"\frac" in stitched_bb) else 1.0
                                    votes[stitched_bb] += (2.10 * bar_mult) / (1.0 + 0.55 * rr)
                        if brain_b3 is not None:
                            nb_b4l, _ = brain_b3.bidirectional_beam_decode_single(bi_l, fm_l, beam_size=4, max_len=45, fsm=fsm)
                            nb_b4r, _ = brain_b3.bidirectional_beam_decode_single(bi_r, fm_r, beam_size=4, max_len=45, fsm=fsm)
                            if nb_b4l and nb_b4r:
                                for rr, (cr_txt, _) in enumerate(nb_b4r[:3]):
                                    stitched_b4 = enhanced_guardrail(f"{nb_b4l[0][0]} {cr_txt}".strip())
                                    if stitched_b4.count("{") == stitched_b4.count("}"):
                                        bar_mult = 1.15 if (has_bar and r"\frac" in stitched_b4) else 1.0
                                        votes[stitched_b4] += (1.35 * bar_mult) / (1.0 + 0.55 * rr)

            # Dual-Brain Token Crossover: if A1 and B5 agree on structure/length with 2-3 diffs, inject single-diff hybrids
            ta_x, tb_x = a1_top.split(), b_top.split()
            if len(ta_x) >= 3 and len(ta_x) == len(tb_x):
                diffs_x = [i for i in range(len(ta_x)) if ta_x[i] != tb_x[i]]
                if 2 <= len(diffs_x) <= 3:
                    for i_d in diffs_x:
                        h1 = " ".join(tb_x[:i_d] + [ta_x[i_d]] + tb_x[i_d + 1:])
                        h2 = " ".join(ta_x[:i_d] + [tb_x[i_d]] + ta_x[i_d + 1:])
                        for hx in (h1, h2):
                            hx_f = enhanced_guardrail(hx)
                            if hx_f.count("{") == hx_f.count("}") and not (strike_erased and r"\overline" in hx_f and r"\overline" not in a1_top):
                                floor_frac = 0.82 if votes.get(hx_f, 0.0) > 0.0 else 0.60
                                votes[hx_f] = max(votes.get(hx_f, 0.0), floor_frac * max(votes.values(), default=1.0))

            top_cands = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)[:4]
            if len(top_cands) >= 2:
                mirror_gray = g_deep if (strike_erased and 'deep_ok' in locals() and deep_ok) else g_clean_blot
                orig_ink = extract_handwritten_ink_mask(mirror_gray)
                max_v = max(1e-6, top_cands[0][1])
                m_scores = [visual_mirror_score(mirror_gray, cand, orig_ink_cache=orig_ink) for cand, _ in top_cands]
                min_m, max_m = min(m_scores), max(m_scores)
                m_span = max(0.05, max_m - min_m)
                rescored = []
                for (cand, v_sc), m_sc in zip(top_cands, m_scores):
                    m_rel = (m_sc - min_m) / m_span
                    toks = cand.strip().split()
                    tids = [vocab.word2idx[w] for w in toks if w in vocab.word2idx]
                    act_cnt = compute_symbol_count_vector(tids, vocab_size=len(vocab))
                    active = (act_cnt > 0.5) | (pred_counts_np > 0.5)
                    cnt_sim = max(0.0, 1.0 - 0.5 * float(np.abs(act_cnt[active] - pred_counts_np[active]).mean())) if active.any() else 0.5
                    s_a = SequenceMatcher(None, toks, a1_top.split()).ratio() if (a1_top and (use_a2 or a1_sc >= -0.45)) else 0.0
                    s_b = SequenceMatcher(None, toks, b_top.split()).ratio() if b_top else 0.0
                    if use_a2 and a2_confident:
                        s_a2 = SequenceMatcher(None, toks, a2_top.split()).ratio()
                        mbr_sim = (s_a + s_a2 + s_b) / 3.0
                    else:
                        mbr_sim = 0.5 * (s_a + s_b) if (use_a2 or a1_sc >= -0.45) else s_b
                    final_sc = 0.62 * (v_sc / max_v) + 0.16 * m_rel + 0.11 * cnt_sim + 0.11 * mbr_sim
                    rescored.append((cand, final_sc))
                pred = max(rescored, key=lambda kv: kv[1])[0]
            else:
                pred = top_cands[0][0] if top_cands else a1_top

        # General physical Overline/Vinculum span check via Visual Mirror (fixes b d \overline{f} -> b \overline{df})
        if r"\overline" in pred:
            pred = refine_overline_span_via_mirror(g_clean_blot, pred)
        if ": :" in pred and " : " in pred:
            pred = refine_colon_via_mirror(g_clean_blot, pred)

        ok_c = (canonicalize_math(pred, False) == canonicalize_math(gt, False))
        ok_m = (canonicalize_math(pred, True) == canonicalize_math(gt, True))
        ens_canon += int(ok_c)
        ens_mod += int(ok_m)

        if verbose_diff:
            st = "EXACT" if ok_m else "DIFF"
            print(f"    #{idx+1:02d} [{st:5s}] GT: {gt} || A1: {a1_top} || B3: {b_top} || ENS: {pred}", flush=True)
            details.append({"idx": idx + 1, "status": st, "gt": gt, "brain_a1": a1_top, "brain_b3": b_top, "ensemble": pred})
        elif (idx + 1) % 50 == 0:
            print(f"    [{name}] {idx+1}/{n} done ({time.time()-t0:.1f}s) | ENS={ens_mod/(idx+1)*100:.1f}%", flush=True)

    agree_prec = round(agreed_ok / max(1, agreed_total) * 100, 2)
    res = {
        "n": n,
        "elapsed_s": round(time.time() - t0, 1),
        "brain_a1_modern_pct": round(a1_mod / n * 100, 2),
        "brain_b3_modern_pct": round(b_mod / n * 100, 2),
        "ensemble_canonical_pct": round(ens_canon / n * 100, 2),
        "ensemble_modern_pct": round(ens_mod / n * 100, 2),
        "dual_brain_agree_count": agreed_total,
        "dual_brain_agree_precision_pct": agree_prec,
    }
    if details:
        res["details"] = details
    print(
        f"  [{name}] N={n} ({res['elapsed_s']}s) | BrainA={res['brain_a1_modern_pct']}% | BrainB3={res['brain_b3_modern_pct']}% "
        f"| Dual-Brain ENS={res['ensemble_modern_pct']}% (Canon {res['ensemble_canonical_pct']}%) "
        f"| Agree={agreed_total}/{n} (Prec {agree_prec}%)",
        flush=True,
    )
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fsm = MathGrammarFSM()
    print("=== LOADING DUAL-BRAIN + 5-BREAKTHROUGH ENSEMBLE (Brain A V12 + Soup + Brain B v3 Complete + Visual Mirror) ===", flush=True)

    brain_a1 = LitCoMER.load_from_checkpoint(CKPT_V12, map_location=device, ckpt_path=None).eval().to(device)
    if hasattr(brain_a1, "set_num_loops"):
        brain_a1.set_num_loops(2)
    brain_a2 = build_model_soup(device)

    brain_b = LeibnizLinearScanNet(vocab_size=len(vocab)).to(device)
    ck_b = torch.load(CKPT_BRAIN_B, map_location=device, weights_only=False)
    brain_b.load_state_dict(ck_b["state_dict"])
    brain_b.eval()

    brain_b3 = LeibnizLinearScanNet(vocab_size=len(vocab)).to(device)
    brain_b3.load_state_dict(torch.load(CKPT_BRAIN_B_V4, map_location=device, weights_only=False)["state_dict"])
    brain_b3.eval()

    tiers = curate_and_classify_samples()
    val_250 = [(p, gt) for p, gt, _ in (tiers[1][-100:] + tiers[2][-100:] + tiers[3][-50:])]
    crohme_test_all = [(it["path"], it["latex"]) for it in json.load(open(CROHME_TEST_MANIFEST, encoding="utf-8"))]
    rng = random.Random(2026)
    crohme_test_250 = rng.sample(crohme_test_all, min(250, len(crohme_test_all)))
    unpub_16 = [(r["path"], r["teacher_gold"]) for r in json.load(open(UNPUB_16_GOLD, encoding="utf-8"))]
    batch2_7 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH2_GOLD, encoding="utf-8"))] if os.path.exists(BATCH2_GOLD) else []

    report = {
        "unpublished_batch1_16": run_benchmark("Unpublished LH35 Batch-1 (16 Gold)", unpub_16, brain_a1, brain_a2, brain_b, device, fsm, verbose_diff=True, brain_b3=brain_b3),
        "unpublished_batch2_7": run_benchmark("Unpublished LH35 Batch-2 BLIND (7 Gold)", batch2_7, brain_a1, brain_a2, brain_b, device, fsm, verbose_diff=True, brain_b3=brain_b3),
        "crohme_2019_250": run_benchmark("CROHME-2019 Official Test", crohme_test_250, brain_a1, brain_a2, brain_b, device, fsm, verbose_diff=False, brain_b3=brain_b3),
        "leibniz_250": run_benchmark("Leibniz-HME 250 Held-Out", val_250, brain_a1, brain_a2, brain_b, device, fsm, verbose_diff=False, brain_b3=brain_b3),
    }
    json.dump(report, open(OUT_REPORT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved Dual-Brain v4 Quad Benchmark Report -> {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
