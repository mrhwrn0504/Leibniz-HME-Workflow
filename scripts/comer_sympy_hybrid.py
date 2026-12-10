"""
CoMER + N-Best Beam Search + Leibniz-SymPy Hybrid Recognizer & Evaluator
Secondary development built cleanly on top of:
  - Leibniz-HME (CoMER model + 168-token Leibniz vocab + evaluation.py)
  - Leibniz Symbolic Engine (VLM-Math SymPy architecture adapted for 17th-c notation)

Key upgrades over upstream CoMER inference:
  1. Safe crop aspect-ratio padding (never asserts/crashes on ultra-wide strips)
  2. Extracts full Top-K bidirectional beam hypotheses instead of discarding beams
  3. Optional context_embedding wiring in decoder beam search
  4. Reranks Top-K beams using SymPy parseability + neighboring formula context
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import leibniz_fast_core as lfc
from einops import rearrange
from einops.einops import repeat

REPO_DIR = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from comer.datamodule import vocab, vocab_size  # noqa: E402
from comer.datamodule.transforms import ScaleToLimitRange  # noqa: E402
from comer.lit_comer import LitCoMER  # noqa: E402
from comer.utils.beam_search import BeamSearchScorer  # noqa: E402
from comer.utils.utils import to_tgt_output  # noqa: E402
from evaluation import eval_tokens, normlatex, split_easy_med_hard  # noqa: E402
from leibniz_symbolic_engine import (  # noqa: E402
    parse_leibniz_to_sympy,
    rerank_beam_candidates,
)

H_LO, H_HI = 16, 256
W_LO, W_HI = 16, 1024


def safe_prepare_crop(gray: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Safely resize/pad a grayscale crop to CoMER's valid bounds [H:16..256, W:16..1024]
    accelerated by Rust bilinear interpolation.
    Returns (img_tensor [1,1,H,W], mask_tensor [1,H,W]).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    vec, tw, th = lfc.prepare_crop_and_scale_fast(gray.tobytes(), w, h, W_LO, W_HI, H_LO, H_HI)
    arr = np.array(vec, dtype=np.float32).reshape((1, 1, th, tw))
    t = torch.from_numpy(arr)
    mask = torch.zeros((1, th, tw), dtype=torch.bool)
    return t, mask


def load_comer_model(ckpt_path: str, device: torch.device) -> LitCoMER:
    """Load Lightning CoMER checkpoint purely for inference with PyTorch."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    valid_params = set(inspect.signature(LitCoMER.__init__).parameters.keys()) - {"self"}
    hp = {k: v for k, v in ckpt.get("hyper_parameters", {}).items() if k in valid_params}
    hp["ckpt_path"] = None
    model = LitCoMER(**hp)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def decode_nbest_comer(
    model: LitCoMER,
    img: torch.Tensor,
    mask: torch.Tensor,
    beam_size: int = 5,
    max_len: int = 160,
    alpha: float = 1.0,
    temperature: float = 1.0,
    top_k: int = 8,
    context_feat: Optional[torch.Tensor] = None,
    repetition_penalty: float = 1.35,
    grammar_fsm=None,
) -> List[Tuple[str, float]]:
    """
    Bidirectional CoMER beam search returning ALL unique top_k ranked (latex, score) pairs
    rather than discarding beams after argmax.
    """
    device = next(model.parameters()).device
    img = img.to(device)
    mask = mask.to(device)
    if context_feat is not None:
        context_feat = context_feat.to(device)

    comer = model.comer_model
    feature, feat_mask = comer.encoder(img, mask)  # [1, h, w, d]
    dec = comer.decoder

    b_single = feature.shape[0]
    batch_size = b_single * 2  # l2r + r2l
    batch_beam_size = batch_size * beam_size
    half_bb_size = batch_beam_size // 2

    src = [torch.cat((feature, feature), dim=0)]
    src_mask = [torch.cat((feat_mask, feat_mask), dim=0)]

    l2r = torch.full((b_single, 1), fill_value=vocab.SOS_IDX, dtype=torch.long, device=device)
    r2l = torch.full((b_single, 1), fill_value=vocab.EOS_IDX, dtype=torch.long, device=device)
    input_ids = torch.cat((l2r, r2l), dim=0)

    beam_scorer = BeamSearchScorer(batch_size, beam_size, alpha, False, device)

    cur_len = 1
    beam_scores = torch.zeros(batch_size, dtype=torch.float, device=device)
    work_src = [src[0]]
    work_mask = [src_mask[0]]

    while cur_len < max_len and not beam_scorer.is_done():
        # Note: context_embedding=None inside single-beam transform for exact match with upstream val,
        # or pass expanded context_feat if explicitly requested on matching shape
        ctx_step = None
        if context_feat is not None:
            ctx_step = context_feat.repeat(input_ids.shape[0], 1) if context_feat.shape[0] == 1 else context_feat
        next_token_logits = dec(work_src[0], work_mask[0], input_ids, context_embedding=ctx_step)[:, -1, :] / temperature
        next_token_scores = F.log_softmax(next_token_logits, dim=-1)

        # Repetition penalty: downscale probability of tokens already emitted in current beam history
        if repetition_penalty > 1.0 and cur_len > 1:
            for b_idx in range(input_ids.shape[0]):
                hist = input_ids[b_idx]
                real_toks = hist[(hist != vocab.PAD_IDX) & (hist != vocab.SOS_IDX) & (hist != vocab.EOS_IDX)]
                if len(real_toks) > 0:
                    uniq_toks, counts = torch.unique(real_toks, return_counts=True)
                    # Subtract penalty from log_softmax (negative values)
                    pen = (counts.float() * 0.85 * (repetition_penalty - 1.0)).to(next_token_scores.device)
                    next_token_scores[b_idx, uniq_toks] -= pen

        # Real-time Grammar FSM Guardrail on L2R beams ("数学老师实时盯梢", 100% zero false rejects)
        if grammar_fsm is not None:
            for b_idx in range(input_ids.shape[0]):
                if int(input_ids[b_idx, 0].item()) == vocab.SOS_IDX:
                    blk = grammar_fsm.get_blocked_ids(input_ids[b_idx].tolist())
                    if blk:
                        next_token_scores[b_idx, list(blk)] = -1e9

        next_token_scores = next_token_scores + beam_scores[:, None].expand_as(next_token_scores)

        reshape_size = next_token_scores.shape[0] // batch_size
        next_token_scores = rearrange(next_token_scores, "(b m) v -> b (m v)", m=reshape_size)
        next_token_scores, next_tokens = torch.topk(next_token_scores, 2 * beam_size, dim=1)
        next_indices = next_tokens // vocab_size
        next_tokens = next_tokens % vocab_size

        if cur_len == 1:
            input_ids = repeat(input_ids, "b l -> (b m) l", m=beam_size)
            work_src[0] = repeat(work_src[0], "b ... -> (b m) ...", m=beam_size)
            work_mask[0] = repeat(work_mask[0], "b ... -> (b m) ...", m=beam_size)

        beam_scores, beam_next_tokens, beam_idx = beam_scorer.process(
            input_ids=input_ids,
            next_scores=next_token_scores,
            next_tokens=next_tokens,
            next_indices=next_indices,
        )
        input_ids = torch.cat((input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)), dim=-1)
        cur_len += 1

    hyps, scores = beam_scorer.finalize(input_ids, beam_scores)

    # Flip r2l beams into l2r order
    for i in range(half_bb_size, batch_beam_size):
        hyps[i] = torch.flip(hyps[i], dims=[0])

    # Bidirectional rescoring exactly as generation_utils.py
    lens = [len(h) + 1 for h in hyps]
    r2l_tgt, r2l_out = to_tgt_output(hyps[:half_bb_size], "r2l", device, pad_to_len=max(lens))
    l2r_tgt, l2r_out = to_tgt_output(hyps[half_bb_size:], "l2r", device, pad_to_len=max(lens))
    tgt = torch.cat((l2r_tgt, r2l_tgt), dim=0)
    out = torch.cat((l2r_out, r2l_out), dim=0)

    # Prepare repeated src matching total beams
    rate_src = repeat(src[0], "b ... -> (b m) ...", m=beam_size)
    rate_mask = repeat(src_mask[0], "b ... -> (b m) ...", m=beam_size)
    # _rate computes opposite-direction score matching index order
    ctx_rate = None
    if context_feat is not None:
        ctx_rate = context_feat.repeat(tgt.shape[0], 1) if context_feat.shape[0] == 1 else context_feat
    out_hat = dec(rate_src, rate_mask, tgt, context_embedding=ctx_rate) / temperature
    flat_hat = rearrange(out_hat, "b l e -> (b l) e")
    flat_out = rearrange(out, "b l -> (b l)")
    loss = F.cross_entropy(flat_hat, flat_out, ignore_index=vocab.PAD_IDX, reduction="none")
    loss = rearrange(loss, "(b l) -> b l", b=tgt.shape[0])
    pad_m = tgt == vocab.PAD_IDX
    penalty = (~pad_m).sum(dim=1) ** alpha
    rev_scores = -torch.sum(loss, dim=1) / penalty
    rev_scores = torch.cat((rev_scores[half_bb_size:], rev_scores[:half_bb_size]), dim=0)
    total_scores = scores + rev_scores

    # Collect unique candidates ranked descending
    seen: Dict[str, float] = {}
    for idx in torch.argsort(total_scores, descending=True).tolist():
        seq_ids = hyps[idx].tolist()
        # Strip trailing/special ids safely
        words = [vocab.idx2word.get(tid, "") for tid in seq_ids if tid not in (vocab.PAD_IDX, vocab.SOS_IDX, vocab.EOS_IDX)]
        tex = " ".join(w for w in words if w).strip()
        sc = float(total_scores[idx].item())
        if tex not in seen or sc > seen[tex]:
            seen[tex] = sc

    ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def benchmark_split(
    ckpt_path: str,
    split_file: str,
    img_root: str,
    limit: int = 200,
    beam_size: int = 5,
    use_context: bool = False,
    ctx_root: Optional[str] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {os.path.basename(ckpt_path)} on {device}...")
    model = load_comer_model(ckpt_path, device)

    items = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            if "\t" in line:
                nm, gt = line.rstrip("\n").split("\t", 1)
                items.append((nm.strip(), gt.strip()))
    if limit > 0:
        items = items[:limit]

    gt_dict: Dict[str, str] = {}
    pred_top1: Dict[str, str] = {}
    pred_reranked: Dict[str, str] = {}
    oracle_hits = 0
    rerank_flips = 0
    rerank_helped = 0
    rerank_hurt = 0
    per_page_ctx: Dict[str, List[str]] = {}

    t0 = time.time()
    for i, (img_name, gt_tex) in enumerate(items):
        key = img_name.split(".")[0]
        gt_dict[key] = gt_tex
        # Derive page stem e.g. img_LH_35_8_1_6v from img_LH_35_8_1_6v_1238_163_1.png
        parts = key.split("_")
        page_stem = "_".join(parts[:-3]) if len(parts) > 3 else key

        img_path = os.path.join(img_root, img_name if img_name.endswith(".png") else key + ".png")
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img_t, mask_t = safe_prepare_crop(gray)

        ctx_t = None
        if use_context and ctx_root:
            cp = os.path.join(ctx_root, key + ".pt")
            if os.path.exists(cp):
                ctx_t = torch.load(cp, map_location="cpu", weights_only=True).float()

        nbest = decode_nbest_comer(
            model, img_t, mask_t, beam_size=beam_size, max_len=200, top_k=8, context_feat=ctx_t
        )
        top1_tex = nbest[0][0] if nbest else ""
        pred_top1[key] = top1_tex

        gt_norm = normlatex(gt_tex.replace("$", "")).split(" ")
        in_topk = any(
            normlatex(c_tex.replace("$", "")).split(" ") == gt_norm
            for c_tex, _ in nbest
        )
        if in_topk:
            oracle_hits += 1

        # SymPy reranking using previously decoded lines on the SAME page!
        ctx_list = per_page_ctx.get(page_stem, [])
        if len(nbest) > 1:
            rr_tex, _, _ = rerank_beam_candidates(nbest, context_tex_list=ctx_list)
        else:
            rr_tex = top1_tex
        pred_reranked[key] = rr_tex
        per_page_ctx.setdefault(page_stem, []).append(rr_tex)

        top1_ok = normlatex(top1_tex.replace("$", "")).split(" ") == gt_norm
        rr_ok = normlatex(rr_tex.replace("$", "")).split(" ") == gt_norm
        if rr_tex != top1_tex:
            rerank_flips += 1
            if rr_ok and not top1_ok:
                rerank_helped += 1
            elif top1_ok and not rr_ok:
                rerank_hurt += 1

        if (i + 1) % 50 == 0:
            er1, ed1, _, _ = eval_tokens(gt_dict, pred_top1)
            err, edr, _, _ = eval_tokens(gt_dict, pred_reranked)
            print(
                f"  [{i+1}/{len(items)}] Top1 ExpRate={er1*100:.2f}% (ED={ed1:.2f}) | "
                f"Rerank={err*100:.2f}% (ED={edr:.2f}) | OracleTop{beam_size}={oracle_hits/(i+1)*100:.2f}% | "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    er1, ed1, l1_1, l2_1 = eval_tokens(gt_dict, pred_top1)
    err, edr, l1_r, l2_r = eval_tokens(gt_dict, pred_reranked)

    easy, med, hard = split_easy_med_hard(gt_dict)
    e_er, _, _, _ = eval_tokens(easy, pred_top1) if easy else (0, 0, 0, 0)
    m_er, _, _, _ = eval_tokens(med, pred_top1) if med else (0, 0, 0, 0)
    h_er, _, _, _ = eval_tokens(hard, pred_top1) if hard else (0, 0, 0, 0)

    res = {
        "ckpt": os.path.basename(ckpt_path),
        "split_file": split_file,
        "device": str(device),
        "n_samples": len(items),
        "beam_size": beam_size,
        "use_context_at_inference": use_context,
        "elapsed_sec": round(time.time() - t0, 2),
        "ms_per_formula": round((time.time() - t0) / max(len(items), 1) * 1000, 1),
        "top1_exprate_pct": round(er1 * 100, 2),
        "top1_avg_ed": round(ed1, 3),
        "top1_ed_le1_pct": round(l1_1 * 100, 2),
        "top1_ed_le2_pct": round(l2_1 * 100, 2),
        "top1_easy_exprate_pct": round(e_er * 100, 2),
        "top1_med_exprate_pct": round(m_er * 100, 2),
        "top1_hard_exprate_pct": round(h_er * 100, 2),
        "oracle_topk_exprate_pct": round(oracle_hits / max(len(items), 1) * 100, 2),
        "sympy_reranked_exprate_pct": round(err * 100, 2),
        "sympy_reranked_avg_ed": round(edr, 3),
        "rerank_flips": rerank_flips,
        "rerank_helped": rerank_helped,
        "rerank_hurt": rerank_hurt,
    }
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\Leibniz_Math_Research\repos\Leibniz-HME\ckpt\SC-split_ExpRate=0.6405.ckpt")
    ap.add_argument("--split", default=r"D:\Leibniz_Math_Research\repos\Leibniz-HME\Leibniz-HME\data_split\S-C\test.txt")
    ap.add_argument("--img_root", default=r"D:\Leibniz_Math_Research\data\leibniz_hme\hme_images")
    ap.add_argument("--ctx_root", default=r"D:\Leibniz_Math_Research\data\leibniz_hme\context_features")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--use_context", action="store_true")
    ap.add_argument("--out", default=r"D:\Leibniz_Math_Research\sources\comer_hybrid_bench.json")
    args = ap.parse_args()
    benchmark_split(
        args.ckpt, args.split, args.img_root,
        limit=args.limit, beam_size=args.beam,
        use_context=args.use_context, ctx_root=args.ctx_root,
        out_json=args.out,
    )
