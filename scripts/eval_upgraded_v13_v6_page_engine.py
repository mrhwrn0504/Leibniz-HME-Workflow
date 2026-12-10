"""
Upgraded V13 + Brain B v6 + Same-Page Context Memory + SymPy Derivation Verifier + 4-Gate Zero-Tolerance Engine!
Evaluates cleanly across ALL 5 Independent Zero-Leak Benchmarks:
  1. Unpublished LH35 Batch-1 (16 Gold)
  2. Unpublished LH35 Batch-2 BLIND (7 Gold)
  3. Unpublished LH35 Batch-3 TRUE BLIND (6 Gold)
  4. Official Leibniz-HME 250 Zero-Leak Held-Out
  5. Official CROHME-2019 Test (250 modern handwritten formulas)

Two-Pass Zero-Leakage Architecture:
  - Pass 1: Upgraded Brain A1 V13 (CoMER + /4+/8 Fine-Stroke FPN) + Brain A2 (Leibniz Specialist Soup)
            + Upgraded Brain B6 (ConvNeXt + /4->/8 FPN + Stroke SE + Causal History Memory)
            + Brain B5 (Focal Strike-Through Council Member) + Fixed Visual Mirror (now handles \\gleich/\\mal/\\Pm/\\surd!).
  - Page Memory Build (100% BLIND): groups crops by manuscript page prefix, builds PageContextMemory
            STRICTLY from Pass-1 high-confidence predictions on that page (NEVER touches ground truth!).
  - Pass 2: Same-Page Geometry Vocabulary + SymPy Algebraic/Differential Step Verification re-ranks
            top-K beam candidates + targeted confusion twins for non-unanimous / anomalous formulas!
  - 4-Gate Zero-Tolerance Admission Controller reports BOTH Overall Accuracy AND Green-Light Purity!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

import sys
import gc
import json
import time
import math
import random
from collections import defaultdict
from difflib import SequenceMatcher
import cv2
import numpy as np
import torch

cv2.setNumThreads(2)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
for p in (SCRIPT_DIR, COMER_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import comer_sympy_hybrid as csh
import eval_dual_brain_ensemble as edb
from comer.lit_comer import LitCoMER
from comer.datamodule import vocab
from finetune_comer_v2 import curate_and_classify_samples
from eval_fast_cascade_soup_tta import canonicalize_math, SOUP_CKPTS
from eval_250_heldout import clean_parchment
from eval_all8_ultra_engine import enhanced_guardrail
from eval_v12_5visual_tricks_unseen16 import (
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
from leibniz_math_structure_tools import (
    MathGrammarFSM,
    extract_handwritten_ink_mask,
    visual_mirror_score,
    compute_symbol_count_vector,
)
from leibniz_linear_scan_brain_b import LeibnizLinearScanNet
from leibniz_linear_scan_brain_b_v6 import LeibnizLinearScanNetV6
from train_brain_a_v13_full import load_comer_v13_checkpoint, CKPT_V13_OUT
from train_brain_b_v6_full import OUT_CKPT as CKPT_B6_OUT
from leibniz_page_context_and_math_verifier import (
    extract_page_group_key,
    PageContextMemory,
    generate_targeted_math_twins,
    evaluate_zero_tolerance_gate4,
)

BATCH3_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_batch3.json"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\upgraded_v13_v6_page_5bench_report.json"


def build_soup_lean(device):
    ck0 = torch.load(SOUP_CKPTS[0][0], map_location="cpu", weights_only=False)
    hp = dict(ck0.get("hyper_parameters", {}))
    hp["ckpt_path"] = None
    sd0 = ck0["state_dict"]
    del ck0
    gc.collect()
    model = LitCoMER(**hp)
    if hasattr(model, "set_num_loops"):
        model.set_num_loops(2)
    merged = {k: v.float() * SOUP_CKPTS[0][1] for k, v in sd0.items()}
    dtypes = {k: v.dtype for k, v in sd0.items()}
    del sd0
    gc.collect()
    for p, w in SOUP_CKPTS[1:]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        del ck
        for k in merged:
            if k in sd and merged[k].shape == sd[k].shape:
                merged[k].add_(sd[k].float(), alpha=w)
        del sd
        gc.collect()
    for k in merged:
        merged[k] = merged[k].to(dtypes[k])
    model.load_state_dict(merged, strict=False)
    del merged, dtypes
    gc.collect()
    return model.eval().to(device)


def run_upgraded_benchmark(name, items, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux=None, verbose_diff=False, enable_page_pass=True, fast_prod=False):
    """
    Two-Pass Zero-Leakage Evaluation:
      Pass 1: Full multi-brain inference + Visual Mirror + Overline/Colon span check
      Pass 2: Blind Same-Page Context Memory + SymPy Algebraic Step Proof + 4-Gate Zero-Tolerance Classification
    """
    t0 = time.time()
    n = len(items)
    pass1_records = []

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

        # Stage 1: Fast Multi-Brain Cross-Check (Upgraded A1 V13 + A2 Soup + Upgraded B6)
        b_s1_a = 2 if fast_prod else 3
        b_s1_b = 2 if fast_prod else 4
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            p_a1 = csh.safe_prepare_crop(cv2.cvtColor(clean_parchment(g_raw_clean), cv2.COLOR_GRAY2RGB))
            nb_a1 = csh.decode_nbest_comer(brain_a1, p_a1[0].to(device), p_a1[1].to(device), beam_size=b_s1_a, top_k=3, grammar_fsm=fsm) if p_a1 is not None else []
            a1_top = enhanced_guardrail(nb_a1[0][0]) if nb_a1 else ""
            a1_sc = float(nb_a1[0][1]) if nb_a1 else -5.0

            b_img, f_mask = edb.prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=1.0)
            nb_b, pred_counts_np = brain_b.bidirectional_beam_decode_single(b_img, f_mask, beam_size=b_s1_b, max_len=85, fsm=fsm)
            nb_b = nb_b[:4]
            b_top = enhanced_guardrail(nb_b[0][0]) if nb_b else ""
            b_sc = float(nb_b[0][1]) if nb_b else -5.0

            ab_agree_fast = bool(a1_top and b_top and canonicalize_math(a1_top, True) == canonicalize_math(b_top, True))
            nb_a2, a2_top, a2_sc = [], "", -5.0
            if paper_med < 235.0 and p_a1 is not None and not (fast_prod and ab_agree_fast):
                nb_a2 = csh.decode_nbest_comer(brain_a2, p_a1[0].to(device), p_a1[1].to(device), beam_size=b_s1_a, top_k=3, grammar_fsm=fsm)
                a2_top = enhanced_guardrail(nb_a2[0][0]) if nb_a2 else ""
                a2_sc = float(nb_a2[0][1]) if nb_a2 else -5.0

        has_bar = has_internal_fraction_bar(g_clean_blot)
        ab_agree = bool(a1_top and b_top and canonicalize_math(a1_top, True) == canonicalize_math(b_top, True))
        a2_tok_sc = a2_sc / max(1, len(a2_top.split()))
        a1_tok_sc = a1_sc / max(1, len(a1_top.split()))
        b_tok_sc = b_sc / max(1, len(b_top.split()))
        a12_agree = bool(
            paper_med < 235.0 and a1_top and a2_top
            and canonicalize_math(a1_top, True) == canonicalize_math(a2_top, True)
            and a2_tok_sc > -0.10 and a1_tok_sc > -0.12
        )
        a2b_agree = bool(
            paper_med < 235.0 and a2_top and b_top
            and canonicalize_math(a2_top, True) == canonicalize_math(b_top, True)
            and a2_tok_sc > -0.12
        )
        shortcut_pred = a2_top if (a12_agree or a2b_agree) else a1_top
        missed_frac = bool(has_bar and r"\frac" not in shortcut_pred)
        syntax_ok = bool(
            shortcut_pred
            and shortcut_pred.count("{") == shortcut_pred.count("}")
            and shortcut_pred.count("(") == shortcut_pred.count(")")
        )
        a2_has_special = bool(
            a2_top and (
                any(tok in a2_top for tok in (r"\mal", r"\gleich", r"\Pm", r"\pmp", r"\comma", r"\zaehlstu", r"\umrahm"))
                or a2_top.endswith(" .")
            )
        )
        ab_ok = ab_agree and (paper_med >= 235.0 or not a2_has_special or a2_tok_sc <= -0.18)

        # Collect candidate pool (for both Stage 2 and Pass-2 Page/Math verification)
        cand_scores = defaultdict(float)
        if not blot_xs and not strike_erased and not missed_frac and syntax_ok and (a12_agree or a2b_agree or ab_ok):
            pred = shortcut_pred
            stage1_agreed = True
            cand_scores[pred] = 1.0
            for c_list in (nb_a1, nb_a2, nb_b):
                for r, (c, _) in enumerate(c_list[:3]):
                    cf = enhanced_guardrail(c)
                    if cf and cf != pred and cf.count("{") == cf.count("}"):
                        cand_scores[cf] = max(cand_scores[cf], 0.90 / (1.0 + 0.25 * r))
        else:
            stage1_agreed = False
            votes = defaultdict(float)
            a2_confident = bool(paper_med < 235.0 and a2_top and a2_tok_sc > -0.22)

            def add_vote(cand, sc, weight, rank=0):
                c_fix = enhanced_guardrail(cand)
                if not c_fix or c_fix.count("{") != c_fix.count("}") or c_fix.count("(") != c_fix.count(")"):
                    return
                if strike_erased and r"\overline" in c_fix and r"\overline" not in a1_top:
                    return
                bar_bonus = 1.08 if (has_bar and r"\frac" in c_fix) else 1.0
                votes[c_fix] += (weight * bar_bonus / (1.0 + 0.70 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))

            for r, (c, s) in enumerate(nb_a1):
                add_vote(c, s, 1.15, r)
            for r, (c, s) in enumerate(nb_b):
                add_vote(c, s, 1.25 if a2_confident else 1.55, r)

            use_a2 = edb.is_leibniz_style(a1_top, b_top, paper_med=paper_med) or (a1_sc > -0.20)
            if use_a2 and nb_a2:
                for r, (c, s) in enumerate(nb_a2):
                    add_vote(c, s, 2.25 if a2_confident else 1.25, r)

            b_s2 = 2 if fast_prod else 4
            if fast_prod and not strike_erased:
                views = [(view_magnifier_crisp(g_clean_blot), 1.05)] if use_a2 else [(view_magnifier_crisp(g_clean_blot), 0.85)]
            else:
                views = [(view_magnifier_crisp(g_clean_blot), 1.05), (view_ink_skeleton(g_clean_blot), 0.75)] if use_a2 else [(view_magnifier_crisp(g_clean_blot), 0.85)]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                a1_w = 1.00 if (use_a2 or a1_sc >= -0.45) else 0.72
                for rgb, vw in views:
                    pv = csh.safe_prepare_crop(rgb)
                    if pv is not None:
                        nb = csh.decode_nbest_comer(brain_a1, pv[0].to(device), pv[1].to(device), beam_size=b_s2, top_k=3, grammar_fsm=fsm)
                        for r, (c, s) in enumerate(nb):
                            add_vote(c, s, a1_w * vw, r)
                if use_a2 and not fast_prod:
                    pv = csh.safe_prepare_crop(view_magnifier_crisp(g_raw_clean))
                    if pv is not None:
                        nb = csh.decode_nbest_comer(brain_a2, pv[0].to(device), pv[1].to(device), beam_size=b_s2, top_k=3, grammar_fsm=fsm)
                        for r, (c, s) in enumerate(nb):
                            add_vote(c, s, 1.35 * (1.55 if a2_confident else 1.00), r)

                mag = 1.20 if g_clean_blot.shape[0] < 96 else 0.90
                b_img_m, f_mask_m = edb.prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=mag)
                nb_bm, _ = brain_b.bidirectional_beam_decode_single(b_img_m, f_mask_m, beam_size=b_s2, max_len=85, fsm=fsm)
                for r, (c, s) in enumerate(nb_bm[:4]):
                    add_vote(c, s, 1.40 if use_a2 else 1.65, r)

                if brain_b_aux is not None and (not use_a2 or strike_erased or blot_xs):
                    b3_im, b3_fm = edb.prep_brain_b_single(g_clean_blot, device, max_h=136, max_w=720, purify=False, magnify=1.0)
                    nb_b3, _ = brain_b_aux.bidirectional_beam_decode_single(b3_im, b3_fm, beam_size=4, max_len=85, fsm=fsm)
                    for r, (c, s) in enumerate(nb_b3[:3]):
                        add_vote(c, s, 1.45 if not use_a2 else 1.15, r)

                g_deep, deep_ok = g_clean_blot, False
                if strike_erased:
                    g_deep, deep_ok = erase_tilted_strikethrough_deep(purify_border_bleed(g))
                    if deep_ok:
                        pv_d = csh.safe_prepare_crop(cv2.cvtColor(clean_parchment(g_deep), cv2.COLOR_GRAY2RGB))
                        if pv_d is not None:
                            nb_d = csh.decode_nbest_comer(brain_a1, pv_d[0].to(device), pv_d[1].to(device), beam_size=4, top_k=3, grammar_fsm=fsm)
                            for r, (c, s) in enumerate(nb_d):
                                add_vote(c, s, 1.15, r)
                        bd_im, bd_fm = edb.prep_brain_b_single(g_deep, device, max_h=136, max_w=720, purify=False, magnify=1.0)
                        nb_bd, _ = brain_b.bidirectional_beam_decode_single(bd_im, bd_fm, beam_size=5, max_len=85, fsm=fsm)
                        for r, (c, s) in enumerate(nb_bd[:4]):
                            add_vote(c, s, 1.35, r)
                        if brain_b_aux is not None:
                            nb_bda, _ = brain_b_aux.bidirectional_beam_decode_single(bd_im, bd_fm, beam_size=5, max_len=85, fsm=fsm)
                            for r, (c, s) in enumerate(nb_bda[:4]):
                                add_vote(c, s, 1.45, r)

                if blot_xs and g_clean_blot.shape[1] >= 320:
                    cuts = [0] + blot_xs + [g_clean_blot.shape[1]]
                    chunks_b, chunks_a, chunks_mix = [], [], []
                    for ci, (a_x, c_x) in enumerate(zip(cuts[:-1], cuts[1:])):
                        if c_x - a_x < 24:
                            continue
                        sub = purify_border_bleed(g_clean_blot[:, a_x:c_x])
                        if ci == 0:
                            sub = edb.trim_left_edge_gap(sub)
                        bi_s, fm_s = edb.prep_brain_b_single(sub, device, max_h=136, max_w=512, purify=False, magnify=1.2)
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
                        pick = sa if (ci == 0 and sa and "," not in sa.rstrip(",")) else (sb or sa)
                        if pick:
                            chunks_mix.append(pick)
                    for chs, w_st in ((chunks_b, 1.45), (chunks_a, 1.45), (chunks_mix, 1.85)):
                        if len(chs) >= 2:
                            stitched_b = enhanced_guardrail(" , ".join(s.rstrip(" ,") for s in chs if s).strip())
                            if stitched_b.count("{") == stitched_b.count("}"):
                                votes[stitched_b] += w_st

                sp = find_mid_whitespace_split(g_clean_blot)
                if sp is not None and not blot_xs and not strike_erased and (not fast_prod or g_clean_blot.shape[1] >= 280):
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
                        bi_l, fm_l = edb.prep_brain_b_single(cv2.cvtColor(gl_crisp, cv2.COLOR_RGB2GRAY), device, max_h=168, max_w=512, purify=False, magnify=1.0)
                        bi_r, fm_r = edb.prep_brain_b_single(cv2.cvtColor(gr_crisp, cv2.COLOR_RGB2GRAY), device, max_h=168, max_w=512, purify=False, magnify=1.0)
                        nb_bl, _ = brain_b.bidirectional_beam_decode_single(bi_l, fm_l, beam_size=4, max_len=45, fsm=fsm)
                        nb_br, _ = brain_b.bidirectional_beam_decode_single(bi_r, fm_r, beam_size=4, max_len=45, fsm=fsm)
                        if nb_bl and nb_br:
                            for rr, (cr_txt, _) in enumerate(nb_br[:3]):
                                stitched_bb = enhanced_guardrail(f"{nb_bl[0][0]} {cr_txt}".strip())
                                if stitched_bb.count("{") == stitched_bb.count("}"):
                                    bar_mult = 1.15 if (has_bar and r"\frac" in stitched_bb) else 1.0
                                    votes[stitched_bb] += (2.10 * bar_mult) / (1.0 + 0.55 * rr)
                        if brain_b_aux is not None:
                            nb_b4l, _ = brain_b_aux.bidirectional_beam_decode_single(bi_l, fm_l, beam_size=4, max_len=45, fsm=fsm)
                            nb_b4r, _ = brain_b_aux.bidirectional_beam_decode_single(bi_r, fm_r, beam_size=4, max_len=45, fsm=fsm)
                            if nb_b4l and nb_b4r:
                                for rr, (cr_txt, _) in enumerate(nb_b4r[:3]):
                                    stitched_b4 = enhanced_guardrail(f"{nb_b4l[0][0]} {cr_txt}".strip())
                                    if stitched_b4.count("{") == stitched_b4.count("}"):
                                        bar_mult = 1.15 if (has_bar and r"\frac" in stitched_b4) else 1.0
                                        votes[stitched_b4] += (1.35 * bar_mult) / (1.0 + 0.55 * rr)

            ta_x, tb_x = a1_top.split(), b_top.split()
            if len(ta_x) >= 3 and len(ta_x) == len(tb_x):
                diffs_x = [i for i in range(len(ta_x)) if ta_x[i] != tb_x[i]]
                if 2 <= len(diffs_x) <= 3:
                    for i_d in diffs_x:
                        for hx in (" ".join(tb_x[:i_d] + [ta_x[i_d]] + tb_x[i_d + 1:]), " ".join(ta_x[:i_d] + [tb_x[i_d]] + ta_x[i_d + 1:])):
                            hx_f = enhanced_guardrail(hx)
                            if hx_f.count("{") == hx_f.count("}") and not (strike_erased and r"\overline" in hx_f and r"\overline" not in a1_top):
                                floor_frac = 0.82 if votes.get(hx_f, 0.0) > 0.0 else 0.60
                                votes[hx_f] = max(votes.get(hx_f, 0.0), floor_frac * max(votes.values(), default=1.0))

            top_cands = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)[:4]
            if len(top_cands) >= 2:
                mirror_gray = g_deep if (strike_erased and deep_ok) else g_clean_blot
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
                    cand_scores[cand] = final_sc
                pred = max(rescored, key=lambda kv: kv[1])[0]
            else:
                pred = top_cands[0][0] if top_cands else a1_top
                cand_scores[pred] = 1.0

        if r"\overline" in pred:
            pred = edb.refine_overline_span_via_mirror(g_clean_blot, pred)
        if ": :" in pred and " : " in pred:
            pred = edb.refine_colon_via_mirror(g_clean_blot, pred)

        # Compute physical Visual Mirror score of final Pass-1 prediction (for 4-Gate controller)
        ink_final = extract_handwritten_ink_mask(g_clean_blot)
        mir_final = float(visual_mirror_score(g_clean_blot, pred, orig_ink_cache=ink_final)) if ink_final is not None else 0.0

        pass1_records.append({
            "idx": idx + 1,
            "path": fpath,
            "page_key": extract_page_group_key(fpath),
            "gt": gt,
            "a1": a1_top, "a2": a2_top, "b": b_top,
            "a1_tok_sc": a1_tok_sc, "a2_tok_sc": a2_tok_sc, "b_tok_sc": b_tok_sc,
            "stage1_agreed": stage1_agreed,
            "pred_p1": pred,
            "cand_scores": dict(cand_scores),
            "mirror": mir_final,
            "paper_med": paper_med,
        })
        if (idx + 1) % 50 == 0:
            p1_ok = sum(1 for r in pass1_records if canonicalize_math(r["pred_p1"], True) == canonicalize_math(r["gt"], True))
            print(f"    [{name} Pass-1] {idx+1}/{n} ({time.time()-t0:.1f}s) | P1={p1_ok/(idx+1)*100:.1f}%", flush=True)

    # Pass 2: Build 100% BLIND PageContextMemory STRICTLY from 4-Gate GREEN (3-Brain Unanimous) predictions!
    page_mems = defaultdict(PageContextMemory)
    for r in pass1_records:
        is_g4_p1, _ = evaluate_zero_tolerance_gate4(
            r["a1"], r["a2"] or r["a1"], r["b"],
            r["a1_tok_sc"], r["a2_tok_sc"] if r["a2"] else r["a1_tok_sc"], r["b_tok_sc"],
            r["mirror"], canonicalize_math, page_bonus=0.0,
        )
        r["is_g4_p1"] = is_g4_p1
        if enable_page_pass and is_g4_p1:
            page_mems[r["page_key"]].add_confident_prediction(r["idx"], r["pred_p1"])

    # Pass 2 Re-ranking + 4-Gate Zero-Tolerance Evaluation
    a1_mod = b_mod = p1_mod = ens_canon = ens_mod = 0
    g4_total = g4_ok = 0
    p2_changes = []
    details = []

    for r in pass1_records:
        gt = r["gt"]
        pred_p1 = r["pred_p1"]
        pred = pred_p1
        pm = page_mems.get(r["page_key"])
        p_bonus_best = pm.score_candidate(r["idx"], pred_p1) if (enable_page_pass and pm is not None) else 0.0

        # NEVER overwrite a 4-Gate GREEN (3-Brain Unanimous) formula! Only help uncertain (Yellow) formulas!
        if enable_page_pass and (not r["is_g4_p1"]) and pm is not None and pm.n_confident >= 2 and r["paper_med"] < 235.0:
            twins = generate_targeted_math_twins(pred_p1, pm)
            pool = dict(r["cand_scores"])
            base_sc = pool.get(pred_p1, 1.0)
            for tw in twins:
                if tw not in pool:
                    pool[tw] = base_sc - 0.06
            if len(pool) >= 2:
                best_c, best_tot = pred_p1, base_sc + p_bonus_best
                for cand, c_sc in pool.items():
                    cb = pm.score_candidate(r["idx"], cand)
                    if cand != pred_p1 and (c_sc + cb) > best_tot + 0.04:
                        best_c, best_tot, p_bonus_best = cand, c_sc + cb, cb
                if best_c != pred_p1:
                    pred = best_c
                    p2_changes.append({
                        "idx": r["idx"], "p1": pred_p1, "p2": pred, "gt": gt,
                        "fixed": (canonicalize_math(pred, True) == canonicalize_math(gt, True)),
                        "broke": (canonicalize_math(pred_p1, True) == canonicalize_math(gt, True) and canonicalize_math(pred, True) != canonicalize_math(gt, True)),
                    })

        # 4-Gate Zero-Tolerance Admission Controller
        is_g4, g4_reason = evaluate_zero_tolerance_gate4(
            r["a1"], r["a2"] or r["a1"], r["b"],
            r["a1_tok_sc"], r["a2_tok_sc"] if r["a2"] else r["a1_tok_sc"], r["b_tok_sc"],
            r["mirror"], canonicalize_math, page_bonus=p_bonus_best,
        )
        ok_c = (canonicalize_math(pred, False) == canonicalize_math(gt, False))
        ok_m = (canonicalize_math(pred, True) == canonicalize_math(gt, True))
        a1_mod += int(canonicalize_math(r["a1"], True) == canonicalize_math(gt, True))
        b_mod += int(canonicalize_math(r["b"], True) == canonicalize_math(gt, True))
        p1_mod += int(canonicalize_math(pred_p1, True) == canonicalize_math(gt, True))
        ens_canon += int(ok_c)
        ens_mod += int(ok_m)
        if is_g4:
            g4_total += 1
            g4_ok += int(ok_m)

        st = "EXACT" if ok_m else "DIFF"
        if verbose_diff:
            tag = "GREEN" if is_g4 else "YEL"
            print(f"    #{r['idx']:02d} [{st:5s}|{tag:5s}] GT: {gt} || A1: {r['a1']} || B6: {r['b']} || ENS: {pred}", flush=True)
        details.append({
            "idx": r["idx"], "status": st, "gate4": "GREEN" if is_g4 else g4_reason,
            "gt": gt, "a1": r["a1"], "a2": r["a2"], "b6": r["b"], "pred_p1": pred_p1, "ensemble": pred,
        })

    g4_prec = round(g4_ok / max(1, g4_total) * 100, 2)
    res = {
        "n": n,
        "elapsed_s": round(time.time() - t0, 1),
        "brain_a1_v13_pct": round(a1_mod / n * 100, 2),
        "brain_b6_pct": round(b_mod / n * 100, 2),
        "pass1_pct": round(p1_mod / n * 100, 2),
        "ensemble_canonical_pct": round(ens_canon / n * 100, 2),
        "ensemble_modern_pct": round(ens_mod / n * 100, 2),
        "exact_count": ens_mod,
        "gate4_green_count": g4_total,
        "gate4_green_ok": g4_ok,
        "gate4_green_purity_pct": g4_prec,
        "pass2_changes": p2_changes,
    }
    if verbose_diff:
        res["details"] = details
    else:
        res["diffs"] = [d for d in details if d["status"] != "EXACT"]
    print(
        f"  [{name}] N={n} ({res['elapsed_s']}s) | A1_V13={res['brain_a1_v13_pct']}% | B6={res['brain_b6_pct']}% "
        f"| P1={res['pass1_pct']}% -> P2+Page={res['ensemble_modern_pct']}% ({ens_mod}/{n}) "
        f"| 4-Gate GREEN={g4_total}/{n} (Purity {g4_ok}/{g4_total} = {g4_prec}%) | P2_edits={len(p2_changes)}",
        flush=True,
    )
    return res


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fsm = MathGrammarFSM()
    print(f"=== LOADING UPGRADED V13 + BRAIN B v6 + PAGE/SYMPY ENGINE | Device={device} ===", flush=True)

    # Load Pure Upgraded Brain A1 V13 FPN (champion on unseen 17th-century Leibniz manuscripts!)
    if os.path.exists(CKPT_V13_OUT):
        brain_a1 = load_comer_v13_checkpoint(CKPT_V13_OUT, device)
        print(f"  Loaded UPGRADED Brain A1 V13 FPN: {CKPT_V13_OUT}", flush=True)
    else:
        ck = torch.load(edb.CKPT_V12, map_location="cpu", weights_only=False)
        hp = dict(ck.get("hyper_parameters", {})); hp["ckpt_path"] = None
        brain_a1 = LitCoMER(**hp)
        brain_a1.set_num_loops(2)
        brain_a1.load_state_dict(ck["state_dict"], strict=False)
        del ck; gc.collect()
        brain_a1 = brain_a1.eval().to(device)
        print(f"  Loaded fallback Brain A1 V12: {edb.CKPT_V12}", flush=True)

    brain_a2 = build_soup_lean(device)

    # Load Upgraded Brain B v6 (falls back cleanly to B5 if B6 ckpt doesn't exist yet)
    if os.path.exists(CKPT_B6_OUT):
        brain_b = LeibnizLinearScanNetV6(vocab_size=len(vocab)).to(device)
        ck_b = torch.load(CKPT_B6_OUT, map_location="cpu", weights_only=False)
        brain_b.load_state_dict(ck_b["state_dict"])
        brain_b.eval()
        del ck_b; gc.collect()
        print(f"  Loaded UPGRADED Brain B v6 (FPN+SE+History): {CKPT_B6_OUT}", flush=True)
    else:
        brain_b = LeibnizLinearScanNet(vocab_size=len(vocab)).to(device)
        ck_b = torch.load(edb.CKPT_BRAIN_B, map_location="cpu", weights_only=False)
        brain_b.load_state_dict(ck_b["state_dict"])
        brain_b.eval()
        del ck_b; gc.collect()
        print(f"  Loaded fallback Brain B5: {edb.CKPT_BRAIN_B}", flush=True)

    # Auxiliary council member: Brain B5 (or B4)
    aux_ckpt = edb.CKPT_BRAIN_B if os.path.exists(CKPT_B6_OUT) else edb.CKPT_BRAIN_B_V4
    brain_b_aux = LeibnizLinearScanNet(vocab_size=len(vocab)).to(device)
    ck_aux = torch.load(aux_ckpt, map_location="cpu", weights_only=False)
    brain_b_aux.load_state_dict(ck_aux["state_dict"])
    brain_b_aux.eval()
    del ck_aux; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    unpub_16 = [(r["path"], r["teacher_gold"]) for r in json.load(open(edb.UNPUB_16_GOLD, encoding="utf-8"))]
    batch2_7 = [(r["path"], r["teacher_gold"]) for r in json.load(open(edb.BATCH2_GOLD, encoding="utf-8"))]
    batch3_6 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH3_GOLD, encoding="utf-8"))]
    crohme_all = [(it["path"], it["latex"]) for it in json.load(open(edb.CROHME_TEST_MANIFEST, encoding="utf-8"))]
    crohme_250 = random.Random(2026).sample(crohme_all, min(250, len(crohme_all)))
    tiers = curate_and_classify_samples()
    val_250 = [(p, gt) for p, gt, _ in (tiers[1][-100:] + tiers[2][-100:] + tiers[3][-50:])]
    del tiers; gc.collect()

    report = {}
    def save_report():
        report["total_elapsed_s"] = round(time.time() - t0, 1)
        json.dump(report, open(OUT_REPORT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    report["batch1_16"] = run_upgraded_benchmark("Unpublished LH35 Batch-1 (16 Gold)", unpub_16, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux, verbose_diff=True)
    save_report(); gc.collect()
    report["batch2_7"] = run_upgraded_benchmark("Unpublished LH35 Batch-2 BLIND (7 Gold)", batch2_7, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux, verbose_diff=True)
    save_report(); gc.collect()
    report["batch3_6"] = run_upgraded_benchmark("Unpublished LH35 Batch-3 TRUE BLIND (6 Gold)", batch3_6, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux, verbose_diff=True)
    save_report(); gc.collect()
    report["leibniz_250"] = run_upgraded_benchmark("Leibniz-HME 250 Held-Out", val_250, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux, verbose_diff=False)
    save_report(); gc.collect()
    if "--skip-crohme" not in sys.argv:
        report["crohme_250"] = run_upgraded_benchmark("CROHME-2019 Official Test (250)", crohme_250, brain_a1, brain_a2, brain_b, device, fsm, brain_b_aux, verbose_diff=False, enable_page_pass=False)
        save_report()
    print(f"\n=== ALL 5 ZERO-LEAK BENCHMARKS COMPLETE ({report['total_elapsed_s']}s) -> {OUT_REPORT} ===", flush=True)


if __name__ == "__main__":
    main()
