"""
All-in-One Ultra-Fast & High-Precision Formula Recognition Engine (All 8 Strategies Combined)
Speed:
  1. Model Soup (3 top Loop=2 checkpoints merged in memory -> 1x cost)
  2. Batched FP16 Encoder + Batched FP16 Greedy L2R Fast Path (batch_size=12)
  3. Tight min-token-logprob Confidence Gate (only ~15-25% enter slow path)
Accuracy:
  4. High-Res Upscaled 3-View TTA (clean + CLAHE + unsharp) on Slow Path
  5. Diverse Second-Opinion Model (Scaled_V11 Loop=1) on Slow Path
  6. Page-Context Geometric/Variable Vocabulary Consistency
  7. Deterministic Geometric + Calculus + Syntax Guardrail
  8. Confidence-Gated 100% Delivery Split (Auto-Pass Precision + Dispute Review Queue)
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
from eval_250_heldout import clean_parchment, levenshtein_tokens
from eval_fast_cascade_soup_tta import build_model_soup, view_clean, view_clahe, view_sharpen, canonicalize_math

CKPT_V11 = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_20k_scaled_v11.ckpt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\all8_ultra_engine_250.json"


def extract_page_key(fname: str) -> str:
    """Extract manuscript page prefix, e.g. img_LH_35_5_10_3v_1323_125_5.png -> LH_35_5_10_3v."""
    m = re.match(r"img_(LH_35_[^_]+_[^_]+_[^_]+)_", fname)
    return m.group(1) if m else "unknown"


def view_highres_clean(gray):
    """Upscale small crops 1.6x before parchment cleanup so -, +, overlines stay crisp."""
    h, w = gray.shape[:2]
    if h < 120 and w < 600:
        gray = cv2.resize(gray, (int(w * 1.6), int(h * 1.6)), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(clean_parchment(gray), cv2.COLOR_GRAY2RGB)


@torch.no_grad()
def batched_fp16_greedy_l2r(model: LitCoMER, img_tensors, max_len=110, batch_size=12):
    """
    Ultra-fast Batched FP16 L2R Greedy Decoder.
    Returns list of (latex_str, mean_logprob, min_logprob) for each input tensor [1, 1, H, W].
    """
    device = next(model.parameters()).device
    comer = model.comer_model
    n = len(img_tensors)
    results = [None] * n

    # Sort by width so padding waste is minimized
    order = sorted(range(n), key=lambda i: (img_tensors[i].shape[3], img_tensors[i].shape[2]))

    for start in range(0, n, batch_size):
        idxs = order[start:start + batch_size]
        bs = len(idxs)
        max_h = ((max(img_tensors[i].shape[2] for i in idxs) + 15) // 16) * 16
        max_w = ((max(img_tensors[i].shape[3] for i in idxs) + 15) // 16) * 16

        b_img = torch.ones((bs, 1, max_h, max_w), dtype=torch.float32, device=device)
        b_mask = torch.ones((bs, max_h, max_w), dtype=torch.bool, device=device)
        for bi, orig_i in enumerate(idxs):
            t = img_tensors[orig_i]
            _, _, h, w = t.shape
            b_img[bi, :, :h, :w] = t[0].to(device)
            b_mask[bi, :h, :w] = False

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            feat, feat_mask = comer.encoder(b_img, b_mask)
            dec = comer.decoder
            input_ids = torch.full((bs, 1), vocab.SOS_IDX, dtype=torch.long, device=device)
            finished = torch.zeros(bs, dtype=torch.bool, device=device)
            sum_lp = torch.zeros(bs, dtype=torch.float32, device=device)
            min_lp = torch.zeros(bs, dtype=torch.float32, device=device)
            tok_cnt = torch.zeros(bs, dtype=torch.float32, device=device)

            for _ in range(max_len):
                logits = dec(feat, feat_mask, input_ids)[:, -1, :]
                lps = F.log_softmax(logits.float(), dim=-1)
                top_lp, next_tok = lps.max(dim=-1)

                active = ~finished
                is_eos = (next_tok == vocab.EOS_IDX)
                keep = active & (~is_eos)
                sum_lp += torch.where(keep, top_lp, torch.zeros_like(top_lp))
                min_lp = torch.where(keep, torch.minimum(min_lp, top_lp), min_lp)
                tok_cnt += keep.float()

                next_tok = torch.where(finished, torch.full_like(next_tok, vocab.PAD_IDX), next_tok)
                input_ids = torch.cat([input_ids, next_tok.unsqueeze(1)], dim=1)
                finished = finished | is_eos
                if finished.all():
                    break

        seq_cpu = input_ids.cpu().tolist()
        for bi, orig_i in enumerate(idxs):
            toks = []
            for tid in seq_cpu[bi][1:]:
                if tid in (vocab.EOS_IDX, vocab.PAD_IDX):
                    break
                toks.append(vocab.idx2word[tid])
            cnt = max(1.0, tok_cnt[bi].item())
            results[orig_i] = (" ".join(toks), sum_lp[bi].item() / cnt, min_lp[bi].item())

    return results


def enhanced_guardrail(latex: str, page_upper_vocab=None) -> str:
    """Deterministic geometric + calculus + page-context guardrail."""
    s = re.sub(r"^(?:\\etc\s+)+", "", latex).strip() or latex
    s = re.sub(r"\{\s*\\int\s*\}", r"\\int", s)
    toks = s.split()
    if not toks:
        return s

    has_calc = any(t in toks for t in ["d", "+", "-", "=", r"\gleich", r"\frac", r"\sqrt", r"\surd", ":", "^", "_"])
    # Case A: 2-token "x \int" with no d/dx -> geometric point label "X S"
    if toks == ["x", r"\int"]:
        return "X S"

    if not has_calc and len(toks) <= 5:
        upper_count = sum(1 for t in toks if len(t) == 1 and t.isupper())
        has_other_digits = any(d in toks for d in ("0", "2", "3", "4", "5", "6", "7", "8", "9"))
        if upper_count >= 1:
            fixed = []
            for idx, t in enumerate(toks):
                if t == r"\int":
                    fixed.append("S")
                elif t == "1" and not has_other_digits and idx > 0 and idx + 1 < len(toks) and toks[idx - 1].isupper() and toks[idx + 1].isupper():
                    fixed.append("I")
                elif t == "x" and (r"\int" in toks or upper_count >= 2):
                    fixed.append("X")
                # Page-context check: if 'G' never appears elsewhere on this page but 'C' appears >= 2 times
                elif t == "G" and page_upper_vocab and page_upper_vocab.get("G", 0) == 0 and page_upper_vocab.get("C", 0) >= 2:
                    fixed.append("C")
                else:
                    fixed.append(t)
            toks = fixed

    return " ".join(toks)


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
    print(f"=== ALL-8 ULTRA ENGINE BENCHMARK | N={n} | Device={device} ===")

    # 1. Load images & prepare fast tensors
    grays = []
    fast_tensors = []
    page_keys = []
    for fpath, _, _ in val_items:
        g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        grays.append(g)
        page_keys.append(extract_page_key(os.path.basename(fpath)))
        if g is None:
            fast_tensors.append(torch.ones((1, 1, 32, 32)))
        else:
            t, _ = csh.safe_prepare_crop(view_clean(g))
            fast_tensors.append(t)

    # 2. Fast Path: Batched FP16 Greedy on Model Soup (Batch=12)
    t_fast0 = time.time()
    soup_model = build_model_soup(device)
    fast_res = batched_fp16_greedy_l2r(soup_model, fast_tensors, max_len=110, batch_size=4)
    t_fast = time.time() - t_fast0
    print(f"[Stage 1] Batched FP16 Fast Path (250 formulas) finished in {t_fast:.2f}s!")

    # Build page-level uppercase geometric vocabulary from high-confidence fast predictions
    page_upper_counts = defaultdict(Counter)
    for i, (pred, mean_lp, min_lp) in enumerate(fast_res):
        if min_lp > -0.35:
            for tok in pred.split():
                if len(tok) == 1 and tok.isupper():
                    page_upper_counts[page_keys[i]][tok] += 1

    # 3. Tight Slow-Path Gate: trigger only on genuinely uncertain / risky formulas (~15-25%)
    slow_indices = []
    for i, (pred, mean_lp, min_lp) in enumerate(fast_res):
        risky = (
            min_lp < -0.55
            or mean_lp < -0.09
            or pred.count("{") != pred.count("}")
            or any(k in pred for k in [r"\mercury", r"\Pm", r"\etc", r"\frac { 0 }"])
        )
        if risky:
            slow_indices.append(i)

    print(f"[Stage 2] Slow-Path triggered on {len(slow_indices)}/{n} ({len(slow_indices)/n*100:.1f}%) uncertain formulas...")

    # Run 3-View High-Res TTA (Soup) + Diverse Model (Scaled_V11) ONLY on slow_indices
    slow_votes = {i: defaultdict(float) for i in slow_indices}
    slow_agree = {i: Counter() for i in slow_indices}

    t_slow0 = time.time()
    # 3a. Soup High-Res + CLAHE + Sharpen (FP16 beam=3)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for i in slow_indices:
            g = grays[i]
            if g is None:
                continue
            for v_fn, vw in ((view_highres_clean, 1.3), (view_clahe, 0.9), (view_sharpen, 0.9)):
                p_v = csh.safe_prepare_crop(v_fn(g))
                if p_v is None:
                    continue
                nb = csh.decode_nbest_comer(soup_model, p_v[0].to(device), p_v[1].to(device), beam_size=3, top_k=3)
                if nb:
                    top_fix = enhanced_guardrail(nb[0][0], page_upper_counts[page_keys[i]])
                    slow_agree[i][top_fix] += 1
                for rank, (cand, sc) in enumerate(nb):
                    c_fix = enhanced_guardrail(cand, page_upper_counts[page_keys[i]])
                    if c_fix.count("{") != c_fix.count("}"):
                        continue
                    slow_votes[i][c_fix] += (vw / (1.0 + 0.8 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))

    del soup_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3b. Diverse Second-Opinion Model (Scaled_V11 Loop=1) ONLY on slow_indices
    if slow_indices and os.path.exists(CKPT_V11):
        v11_model = LitCoMER.load_from_checkpoint(CKPT_V11, map_location=device, ckpt_path=None).eval().to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            for i in slow_indices:
                g = grays[i]
                if g is None:
                    continue
                p_v = csh.safe_prepare_crop(view_highres_clean(g))
                if p_v is None:
                    continue
                nb = csh.decode_nbest_comer(v11_model, p_v[0].to(device), p_v[1].to(device), beam_size=3, top_k=3)
                if nb:
                    top_fix = enhanced_guardrail(nb[0][0], page_upper_counts[page_keys[i]])
                    slow_agree[i][top_fix] += 1
                for rank, (cand, sc) in enumerate(nb):
                    c_fix = enhanced_guardrail(cand, page_upper_counts[page_keys[i]])
                    if c_fix.count("{") != c_fix.count("}"):
                        continue
                    slow_votes[i][c_fix] += (1.1 / (1.0 + 0.8 * rank)) * math.exp(max(-3.0, min(0.0, float(sc))))
        del v11_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    t_slow = time.time() - t_slow0

    # 4. Final Assembly + 100% Delivery Confidence Split
    strict_ok, canon_ok, modern_ok = 0, 0, 0
    autopass_total, autopass_modern_ok = 0, 0
    dispute_queue = []
    errors = []

    for i, (fpath, gt, lvl) in enumerate(val_items):
        fast_pred, mean_lp, min_lp = fast_res[i]
        if i in slow_votes and slow_votes[i]:
            pred = max(slow_votes[i].items(), key=lambda kv: kv[1])[0]
            # Auto-pass slow item only if >= 3 of 4 (3 views + V11) strictly agree
            top_v = slow_agree[i].most_common(1)[0][1] if slow_agree[i] else 0
            is_autopass = (top_v >= 3)
        else:
            pred = enhanced_guardrail(fast_pred, page_upper_counts[page_keys[i]])
            is_autopass = True

        s_ok = (levenshtein_tokens(pred, gt) == 0)
        c_ok = (canonicalize_math(pred, False) == canonicalize_math(gt, False))
        m_ok = (canonicalize_math(pred, True) == canonicalize_math(gt, True))

        strict_ok += int(s_ok)
        canon_ok += int(c_ok)
        modern_ok += int(m_ok)

        if is_autopass:
            autopass_total += 1
            autopass_modern_ok += int(m_ok)
        else:
            dispute_queue.append({"file": os.path.basename(fpath), "level": lvl, "pred": pred, "gt": gt, "correct": m_ok})

        if not m_ok:
            errors.append({
                "file": os.path.basename(fpath),
                "level": lvl,
                "autopass": is_autopass,
                "min_lp": round(min_lp, 3),
                "gt": gt,
                "pred": pred,
            })

    total_elapsed = round(time.time() - t0, 1)
    report = {
        "total_elapsed_sec": total_elapsed,
        "fast_path_sec": round(t_fast, 2),
        "slow_path_sec": round(t_slow, 2),
        "speedup_vs_4model_1314s": round(1314.0 / max(1.0, total_elapsed), 2),
        "slow_path_count": len(slow_indices),
        "slow_path_pct": round(len(slow_indices) / n * 100, 2),
        "strict_exact_pct": round(strict_ok / n * 100, 2),
        "canonical_math_exact_pct": round(canon_ok / n * 100, 2),
        "modern_calculus_exact_pct": round(modern_ok / n * 100, 2),
        "delivery_gate": {
            "autopass_count": autopass_total,
            "autopass_pct": round(autopass_total / n * 100, 2),
            "autopass_precision_pct": round(autopass_modern_ok / max(1, autopass_total) * 100, 2),
            "dispute_review_count": len(dispute_queue),
            "dispute_review_pct": round(len(dispute_queue) / n * 100, 2),
        },
        "remaining_real_errors": len(errors),
        "errors": errors,
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== ALL-8 ULTRA ENGINE COMPLETE ({total_elapsed}s | {report['speedup_vs_4model_1314s']}x FASTER!) ===")
    print(f"  Fast Path (250 batched FP16) : {report['fast_path_sec']}s")
    print(f"  Slow Path ({len(slow_indices)} items)        : {report['slow_path_sec']}s")
    print(f"  Canonical Math Exact         : {report['canonical_math_exact_pct']}% ({canon_ok}/{n})")
    print(f"  Modern Calculus Exact        : {report['modern_calculus_exact_pct']}% ({modern_ok}/{n})")
    dg = report["delivery_gate"]
    print(f"  Auto-Pass Gate               : {dg['autopass_pct']}% ({dg['autopass_count']}/{n}) at {dg['autopass_precision_pct']}% precision | Dispute Queue: {dg['dispute_review_count']} ({dg['dispute_review_pct']}%)")


if __name__ == "__main__":
    main()
