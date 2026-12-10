"""
Brain B v3 ("Complete Edition / 完全体"):
Non-Transformer 5-in-1 SOTA Math Architecture (2024-2026 Frontier Fusion):
  1. Dual-Stream 2-Channel Input: [Cleaned Parchment Gray, High-Contrast Ink Skeleton]
  2. Large-Kernel 7x7 ConvNeXt + True 2D Axial Bidirectional Linear-Scan (Horizontal + Vertical, O(H+W), ZERO Transformer!)
  3. CAN Spatial Symbol Counter ("先点人头再认名字"): predicts 2D density & counts of every symbol, injected into decoders
  4. PosFormer/TAMER 2D Structural Floor Head ("认立体楼层"): predicts MAIN/NUM/DEN/SUP/SUB/SQRT/CTRL at every step
  5. BAT-TDv2 Bidirectional Dual-Head Coverage Decoder ("正着读 + 倒着读两头夹击") + Real-Time Grammar FSM Beam Search!
"""
import os
import sys
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMER_REPO not in sys.path:
    sys.path.insert(0, COMER_REPO)

from comer.datamodule import vocab
from leibniz_math_structure_tools import NUM_FLOORS, MathGrammarFSM, compute_symbol_count_vector


def make_dual_stream_input(gray: np.ndarray, augment_bleed: bool = False) -> np.ndarray:
    """
    Returns [2, H, W] float32 array in [0, 1]:
      Channel 0: Parchment-cleaned grayscale (preserves pen pressure & subtle strokes)
      Channel 1: Pure high-contrast ink skeleton (invariant to paper color, stains, & pen thickness)
    """
    blur = cv2.blur(gray, (35, 35))
    clean = np.clip((gray.astype(np.float32) / (blur.astype(np.float32) + 1e-5)) * 225.0, 0, 255).astype(np.uint8)

    if augment_bleed:
        H, W = clean.shape[:2]
        if random.random() < 0.45 and H >= 20 and W >= 20:
            sy = random.uniform(0.90, 1.08)
            sx = random.uniform(0.90, 1.08)
            nh = max(16, min(128, int(round(H * sy))))
            nw = max(16, min(512, int(round(W * sx))))
            clean = cv2.resize(clean, (nw, nh), interpolation=cv2.INTER_LINEAR)
            H, W = clean.shape[:2]

        if random.random() < 0.25:
            k = np.ones((2, 2), np.uint8)
            clean = cv2.erode(clean, k, iterations=1) if random.random() < 0.5 else cv2.dilate(clean, k, iterations=1)

        alpha = random.uniform(0.84, 1.16)
        beta = random.uniform(-18, 12)
        clean = np.clip(clean.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.35 and H >= 32:
            bh = random.randint(2, max(3, int(H * 0.12)))
            y_band = (0, bh) if random.random() < 0.5 else (H - bh, H)
            x1 = random.randint(0, max(0, W - 20))
            x2 = min(W, x1 + random.randint(12, max(16, int(W * 0.35))))
            sliver = clean[y_band[0]:y_band[1], x1:x2]
            for _ in range(random.randint(2, 5)):
                sx = random.randint(0, max(0, sliver.shape[1] - 4))
                sw = random.randint(2, max(3, min(10, sliver.shape[1] - sx)))
                sliver[:, sx:sx + sw] = np.minimum(sliver[:, sx:sx + sw], random.randint(45, 115))

        # Left/Right edge neighbor sliver (15% chance) -> prevents stray '1' hallucination at borders
        if random.random() < 0.15 and W >= 48 and H >= 24:
            bw_lr = random.randint(2, max(3, int(W * 0.05)))
            x_sl = (0, bw_lr) if random.random() < 0.5 else (W - bw_lr, W)
            y1 = random.randint(0, max(0, H - 14))
            y2 = min(H, y1 + random.randint(8, max(10, int(H * 0.45))))
            clean[y1:y2, x_sl[0]:x_sl[1]] = np.minimum(clean[y1:y2, x_sl[0]:x_sl[1]], random.randint(50, 120))

        # Realistic horizontal strike-through deletion line (8% chance) -> teaches Brain B NOT to confuse strike-through with \frac!
        if random.random() < 0.08 and H >= 28 and W >= 56:
            y_mid1 = random.randint(int(H * 0.38), int(H * 0.62))
            y_mid2 = max(2, min(H - 3, y_mid1 + random.randint(-4, 4)))
            cv2.line(clean, (random.randint(0, 6), y_mid1), (W - random.randint(1, 6), y_mid2), random.randint(45, 95), thickness=random.choice([1, 2]))

    bw = cv2.adaptiveThreshold(clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11)
    ch0 = clean.astype(np.float32) / 255.0
    ch1 = bw.astype(np.float32) / 255.0
    return np.stack([ch0, ch1], axis=0)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class DualStreamConvNeXtEncoder(nn.Module):
    """Encodes [B, 2, H, W] -> [B, D, H/8, W/8] high-res grid via ConvNeXt7x7 + 2D Axial Bidirectional Linear-Scan."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.stage1 = nn.Sequential(ConvNeXtBlock(64), ConvNeXtBlock(64))
        self.down1 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=2, stride=2), nn.GroupNorm(8, 128), nn.GELU())
        self.stage2 = nn.Sequential(ConvNeXtBlock(128), ConvNeXtBlock(128))
        self.down2 = nn.Sequential(nn.Conv2d(128, out_dim, kernel_size=2, stride=2), nn.GroupNorm(8, out_dim), nn.GELU())
        self.stage3 = nn.Sequential(ConvNeXtBlock(out_dim), ConvNeXtBlock(out_dim), ConvNeXtBlock(out_dim), ConvNeXtBlock(out_dim))

        self.row_scan = nn.GRU(out_dim, out_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.col_scan = nn.GRU(out_dim, out_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.scan_norm = nn.GroupNorm(8, out_dim)
        self.coord_proj = nn.Sequential(
            nn.Conv2d(out_dim + 2, out_dim, kernel_size=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        h = self.stage1(self.stem(x))       # /2
        h = self.stage2(self.down1(h))      # /4
        h = self.stage3(self.down2(h))      # /8 (crisp 2x finer grid!)
        B, D, fh, fw = h.shape

        rows = h.permute(0, 2, 3, 1).reshape(B * fh, fw, D)
        row_out, _ = self.row_scan(rows)
        row_out = row_out.reshape(B, fh, fw, D).permute(0, 3, 1, 2)

        cols = h.permute(0, 3, 2, 1).reshape(B * fw, fh, D)
        col_out, _ = self.col_scan(cols)
        col_out = col_out.reshape(B, fw, fh, D).permute(0, 3, 2, 1)

        h = self.scan_norm(h + row_out + col_out)
        yy = torch.linspace(-1.0, 1.0, fh, device=x.device, dtype=h.dtype).view(1, 1, fh, 1).expand(B, 1, fh, fw)
        xx = torch.linspace(-1.0, 1.0, fw, device=x.device, dtype=h.dtype).view(1, 1, 1, fw).expand(B, 1, fh, fw)
        return self.coord_proj(torch.cat([h, yy, xx], dim=1))


class SpatialSymbolCounter(nn.Module):
    """CAN-inspired 2D Spatial Symbol Counter ("先点人头再认名字"): predicts count of every vocab symbol."""
    def __init__(self, enc_dim: int, vocab_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(enc_dim, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, vocab_size, kernel_size=1),
        )
        # Initialize bias negatively so initial softplus spatial sum is near realistic low counts
        nn.init.constant_(self.net[-1].bias, -4.2)

    def forward(self, feat, feat_mask=None):
        density = F.softplus(self.net(feat))  # [B, V, fh, fw] >= 0
        if feat_mask is not None:
            density = density * (~feat_mask).to(density.dtype).unsqueeze(1)
        return density.sum(dim=(2, 3))  # [B, V]


class LinearScanCoverageDecoder(nn.Module):
    """
    Non-Transformer Linear-Scan Coverage Decoder with:
      - Sharp 4-Head Scaled Dot-Product Spatial Attention + 2D Coverage Penalty (locks onto strokes fast!)
      - CAN symbol-count conditioned initial state
      - Optional PosFormer/TAMER 2D Structural Floor auxiliary head
      - Real-time Grammar FSM constrained beam search
      - Exact sequence log-prob scorer for bidirectional L2R+R2L mutual reranking
    """
    def __init__(self, vocab_size: int, enc_dim: int = 256, hid_dim: int = 384, emb_dim: int = 256, num_heads: int = 4, shared_emb=None, predict_floor: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.hid_dim = hid_dim
        self.num_heads = num_heads
        self.head_dim = enc_dim // num_heads
        self.predict_floor = predict_floor
        self.emb = shared_emb if shared_emb is not None else nn.Embedding(vocab_size, emb_dim, padding_idx=vocab.PAD_IDX)
        self.init_h = nn.Linear(enc_dim, hid_dim)
        self.count_proj = nn.Linear(vocab_size, hid_dim)
        self.gru1 = nn.GRUCell(emb_dim, hid_dim)
        self.gru2 = nn.GRUCell(enc_dim, hid_dim)

        # Sharp 4-head scaled dot-product spatial attention + explicit coverage inhibition
        self.q_proj = nn.Linear(hid_dim, enc_dim)
        self.k_proj = nn.Conv2d(enc_dim, enc_dim, kernel_size=1)
        self.k_norm = nn.LayerNorm(enc_dim)
        self.cov_conv = nn.Conv2d(1, num_heads, kernel_size=5, padding=2, bias=False)

        # No raw `e` bypass into out_proj -> forces visual context `ctx` to actually see the image!
        self.out_proj = nn.Sequential(
            nn.Linear(hid_dim + enc_dim, hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, vocab_size),
        )
        if predict_floor:
            self.floor_head = nn.Linear(hid_dim + enc_dim, NUM_FLOORS)

    def _init_state(self, feat, feat_mask, count_vec=None):
        if feat_mask is not None:
            valid = (~feat_mask).to(feat.dtype).unsqueeze(1)
            pooled = (feat * valid).sum(dim=(2, 3)) / valid.sum(dim=(2, 3)).clamp(min=1.0)
        else:
            pooled = feat.mean(dim=(2, 3))
        base = self.init_h(pooled)
        if count_vec is not None:
            base = base + self.count_proj(torch.log1p(count_vec.clamp(min=0.0, max=12.0)))
        return torch.tanh(base)

    def _prep_kv(self, feat, feat_mask):
        B, D, fh, fw = feat.shape
        HW = fh * fw
        k = self.k_proj(feat).reshape(B, D, HW).transpose(1, 2)  # [B, HW, D]
        k = self.k_norm(k).reshape(B, HW, self.num_heads, self.head_dim).permute(0, 2, 3, 1).contiguous()  # [B, H, dh, HW]
        v_flat = feat.reshape(B, D, HW).transpose(1, 2).reshape(B, HW, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()  # [B, H, HW, dh]
        fmask = feat_mask.reshape(B, 1, HW) if feat_mask is not None else None
        return k, v_flat, fmask, fh, fw

    def _step_fast(self, e, h_prev, k_heads, v_heads, fmask, cov_map, fh, fw):
        B = e.shape[0]
        h1 = self.gru1(e, h_prev)
        q = self.q_proj(h1).view(B, self.num_heads, 1, self.head_dim)  # [B, H, 1, dh]
        attn_logits = torch.matmul(q, k_heads).squeeze(2) * (self.head_dim ** -0.5)  # [B, H, HW]
        # Coverage bias penalizes already-read cells across heads
        cov_bias = self.cov_conv(cov_map).reshape(B, self.num_heads, fh * fw)
        attn_logits = attn_logits - F.softplus(cov_bias)
        if fmask is not None:
            attn_logits = attn_logits.masked_fill(fmask, -1e4)
        alpha_h = F.softmax(attn_logits, dim=-1)  # [B, H, HW]
        cov_next = cov_map + alpha_h.mean(dim=1).view(B, 1, fh, fw)

        ctx = torch.matmul(alpha_h.unsqueeze(2), v_heads).squeeze(2).reshape(B, self.num_heads * self.head_dim)
        h2 = self.gru2(ctx, h1)
        return torch.cat([h2, ctx], dim=-1), h2, cov_next

    def _step(self, prev_tok, h_prev, feat, k_heads, v_heads, fmask, cov_map):
        B, D, fh, fw = feat.shape
        e = self.emb(prev_tok)
        joint, h2, cov_next = self._step_fast(e, h_prev, k_heads, v_heads, fmask, cov_map, fh, fw)
        logits = self.out_proj(joint)
        floor_logits = self.floor_head(joint) if self.predict_floor else None
        return logits, floor_logits, h2, cov_next

    def forward(self, feat, feat_mask, target_ids, count_vec=None):
        B, D, fh, fw = feat.shape
        k_heads, v_heads, fmask, fh, fw = self._prep_kv(feat, feat_mask)
        h = self._init_state(feat, feat_mask, count_vec)
        cov = torch.zeros((B, 1, fh, fw), device=feat.device, dtype=feat.dtype)

        emb_all = self.emb(target_ids[:, :-1])
        T = emb_all.shape[1]
        joints = []
        for t in range(T):
            joint, h, cov = self._step_fast(emb_all[:, t], h, k_heads, v_heads, fmask, cov, fh, fw)
            joints.append(joint)

        joint_seq = torch.stack(joints, dim=1)
        tok_out = self.out_proj(joint_seq)
        if self.predict_floor:
            return tok_out, self.floor_head(joint_seq)
        return tok_out

    @torch.no_grad()
    def score_sequence_single(self, feat_1, feat_mask_1, count_1, full_ids):
        if len(full_ids) < 2:
            return -5.0
        _, D, fh, fw = feat_1.shape
        k_h, v_h, fmask, fh, fw = self._prep_kv(feat_1, feat_mask_1)
        h = self._init_state(feat_1, feat_mask_1, count_1)
        cov = torch.zeros((1, 1, fh, fw), device=feat_1.device, dtype=feat_1.dtype)
        total_lp = 0.0
        steps = len(full_ids) - 1
        for t in range(steps):
            prev_t = torch.tensor([full_ids[t]], dtype=torch.long, device=feat_1.device)
            logits, _, h, cov = self._step(prev_t, h, feat_1, k_h, v_h, fmask, cov)
            total_lp += F.log_softmax(logits.float(), dim=-1)[0, full_ids[t + 1]].item()
        return total_lp / max(1, steps)

    @torch.no_grad()
    def greedy_decode(self, feat, feat_mask=None, count_vec=None, max_len: int = 90):
        B, D, fh, fw = feat.shape
        k_h, v_h, fmask, fh, fw = self._prep_kv(feat, feat_mask)
        h = self._init_state(feat, feat_mask, count_vec)
        cov = torch.zeros((B, 1, fh, fw), device=feat.device, dtype=feat.dtype)
        cur = torch.full((B,), vocab.SOS_IDX, dtype=torch.long, device=feat.device)

        seqs = [[] for _ in range(B)]
        done = [False] * B
        for _ in range(max_len):
            logits, _, h, cov = self._step(cur, h, feat, k_h, v_h, fmask, cov)
            nxt = logits.argmax(dim=-1)
            nxt_list = nxt.tolist()
            all_done = True
            for bi, tid in enumerate(nxt_list):
                if not done[bi]:
                    if tid == vocab.EOS_IDX or tid == vocab.PAD_IDX:
                        done[bi] = True
                    else:
                        seqs[bi].append(vocab.idx2word[tid])
                        all_done = False
            if all_done:
                break
            cur = nxt
        return [" ".join(s) for s in seqs]

    @torch.no_grad()
    def beam_decode_single(self, feat_1, feat_mask_1=None, count_1=None, beam_size: int = 5, max_len: int = 90, fsm=None):
        _, D, fh, fw = feat_1.shape
        k_h, v_h, fmask, fh, fw = self._prep_kv(feat_1, feat_mask_1)
        h0 = self._init_state(feat_1, feat_mask_1, count_1)
        cov0 = torch.zeros((1, 1, fh, fw), device=feat_1.device, dtype=feat_1.dtype)

        beams = [(0.0, [vocab.SOS_IDX], h0, cov0)]
        finished = []

        for _ in range(max_len):
            if not beams:
                break
            K = len(beams)
            prev_tok = torch.tensor([b[1][-1] for b in beams], dtype=torch.long, device=feat_1.device)
            h_cat = torch.cat([b[2] for b in beams], dim=0)
            cov_cat = torch.cat([b[3] for b in beams], dim=0)
            f_exp = feat_1.expand(K, -1, -1, -1)
            k_exp = k_h.expand(K, -1, -1, -1)
            v_exp = v_h.expand(K, -1, -1, -1)
            fm_exp = fmask.expand(K, -1, -1) if fmask is not None else None

            logits, _, h_next, cov_next = self._step(prev_tok, h_cat, f_exp, k_exp, v_exp, fm_exp, cov_cat)
            lprobs = F.log_softmax(logits.float(), dim=-1)

            if fsm is not None:
                for bi, (_, seq, _, _) in enumerate(beams):
                    blk = fsm.get_blocked_ids(seq)
                    if blk:
                        lprobs[bi, list(blk)] = -1e9

            topk_lp, topk_id = lprobs.topk(beam_size, dim=-1)
            candidates = []
            for bi, (cum_lp, seq, _, _) in enumerate(beams):
                for ki in range(beam_size):
                    lp_val = float(topk_lp[bi, ki].item())
                    if lp_val < -1e6:
                        continue
                    tid = int(topk_id[bi, ki].item())
                    nlp = cum_lp + lp_val
                    if tid == vocab.EOS_IDX or tid == vocab.PAD_IDX:
                        finished.append((nlp / (max(1, len(seq)) ** 0.7), seq[1:]))
                    else:
                        candidates.append((nlp, seq + [tid], h_next[bi:bi + 1], cov_next[bi:bi + 1]))

            candidates.sort(key=lambda x: x[0] / (max(1, len(x[1])) ** 0.7), reverse=True)
            beams = candidates[:beam_size]
            if len(finished) >= beam_size and (not beams or finished[0][0] > beams[0][0] / (max(1, len(beams[0][1])) ** 0.7)):
                break

        for cum_lp, seq, _, _ in beams:
            finished.append((cum_lp / (max(1, len(seq)) ** 0.7), seq[1:]))
        finished.sort(key=lambda x: x[0], reverse=True)
        return finished[:beam_size]


class LeibnizLinearScanNet(nn.Module):
    """
    Brain B v3 ("完全体"):
      Dual-Stream ConvNeXt + 2D Axial Linear-Scan + CAN Symbol Counter
      + PosFormer 2D Floor Head + Bidirectional L2R/R2L Coverage Decoders!
    """
    def __init__(self, vocab_size: int = len(vocab)):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder = DualStreamConvNeXtEncoder(out_dim=256)
        self.counter = SpatialSymbolCounter(enc_dim=256, vocab_size=vocab_size)
        self.dec_l2r = LinearScanCoverageDecoder(vocab_size=vocab_size, enc_dim=256, hid_dim=384, emb_dim=256, predict_floor=True)
        self.dec_r2l = LinearScanCoverageDecoder(vocab_size=vocab_size, enc_dim=256, hid_dim=384, emb_dim=256, shared_emb=self.dec_l2r.emb, predict_floor=False)

    def forward(self, imgs_2ch, feat_mask, l2r_ids, r2l_ids):
        feat = self.encoder(imgs_2ch)
        pred_counts = self.counter(feat, feat_mask)
        l2r_logits, floor_logits = self.dec_l2r(feat, feat_mask, l2r_ids, pred_counts)
        r2l_logits = self.dec_r2l(feat, feat_mask, r2l_ids, pred_counts)
        return l2r_logits, floor_logits, r2l_logits, pred_counts

    @torch.no_grad()
    def decode(self, imgs_2ch, feat_mask=None, max_len: int = 90):
        feat = self.encoder(imgs_2ch)
        pred_counts = self.counter(feat, feat_mask)
        return self.dec_l2r.greedy_decode(feat, feat_mask=feat_mask, count_vec=pred_counts, max_len=max_len)

    @torch.no_grad()
    def bidirectional_beam_decode_single(self, img_2ch_1, feat_mask_1=None, beam_size: int = 5, max_len: int = 90, fsm=None):
        """
        Full 5-in-1 Decoding:
          1. Encode once + CAN Symbol Count once
          2. L2R Grammar-Constrained Beam Search
          3. R2L Reverse Beam Search -> flipped back to L2R order
          4. Mutual L2R + R2L + CAN-Count reranking!
        Returns (ranked_list_of_(latex_str, score), pred_counts_np)
        """
        if fsm is None:
            fsm = MathGrammarFSM()
        feat = self.encoder(img_2ch_1)
        pred_counts = self.counter(feat, feat_mask_1)
        counts_np = pred_counts[0].float().cpu().numpy()

        # Forward L2R (with Grammar FSM) + Reverse R2L
        l2r_beams = self.dec_l2r.beam_decode_single(feat, feat_mask_1, pred_counts, beam_size=beam_size, max_len=max_len, fsm=fsm)
        r2l_beams = self.dec_r2l.beam_decode_single(feat, feat_mask_1, pred_counts, beam_size=max(3, beam_size - 1), max_len=max_len, fsm=None)

        # Build deduplicated candidate pool of token-ID sequences (in L2R order)
        cand_pool = {}
        for _, tids in l2r_beams:
            if tids:
                cand_pool[tuple(tids)] = True
        for _, rtids in r2l_beams:
            if rtids:
                ftids = list(reversed(rtids))
                s_tmp = " ".join(vocab.idx2word[t] for t in ftids)
                if s_tmp.count("{") == s_tmp.count("}"):
                    cand_pool[tuple(ftids)] = True

        if not cand_pool:
            return [("", -5.0)], counts_np

        scored = []
        for tids_tup in cand_pool.keys():
            tids = list(tids_tup)
            f_ids = [vocab.SOS_IDX] + tids + [vocab.EOS_IDX]
            r_ids = [vocab.SOS_IDX] + list(reversed(tids)) + [vocab.EOS_IDX]
            s_l2r = self.dec_l2r.score_sequence_single(feat, feat_mask_1, pred_counts, f_ids)
            s_r2l = self.dec_r2l.score_sequence_single(feat, feat_mask_1, pred_counts, r_ids)

            # CAN Symbol Count consistency penalty (comparing actual symbol counts vs predicted counts)
            act_cnt = compute_symbol_count_vector(tids, vocab_size=self.vocab_size)
            active_mask = (act_cnt > 0.5) | (counts_np > 0.5)
            cnt_err = float(np.abs(act_cnt[active_mask] - counts_np[active_mask]).mean()) if active_mask.any() else 0.0

            joint_sc = 0.55 * s_l2r + 0.35 * s_r2l - 0.25 * cnt_err
            tex = " ".join(vocab.idx2word[t] for t in tids)
            scored.append((tex, round(joint_sc, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:beam_size], counts_np


if __name__ == "__main__":
    import time
    use_cpu = ("--cpu" in sys.argv) or (not torch.cuda.is_available())
    dev = torch.device("cpu" if use_cpu else "cuda")
    net = LeibnizLinearScanNet().to(dev)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    x = torch.randn(2, 2, 64, 192, device=dev)
    fm = torch.zeros(2, 8, 24, dtype=torch.bool, device=dev)
    y = torch.randint(3, len(vocab), (2, 16), device=dev)
    y[:, 0] = vocab.SOS_IDX
    y[:, -1] = vocab.EOS_IDX
    yr = y.clone()
    t0 = time.time()
    l2r_lg, fl_lg, r2l_lg, p_cnt = net(x, fm, y, yr)
    loss = (
        F.cross_entropy(l2r_lg.reshape(-1, l2r_lg.size(-1)), y[:, 1:].reshape(-1))
        + 0.5 * F.cross_entropy(r2l_lg.reshape(-1, r2l_lg.size(-1)), yr[:, 1:].reshape(-1))
        + 0.18 * F.cross_entropy(fl_lg.reshape(-1, NUM_FLOORS), torch.zeros((2 * 15,), dtype=torch.long, device=dev))
        + 0.25 * F.smooth_l1_loss(p_cnt, torch.zeros_like(p_cnt))
    )
    loss.backward()
    net.eval()
    ranked, cnts = net.bidirectional_beam_decode_single(x[:1], fm[:1], beam_size=3, max_len=10)
    print(f"Brain B v3 Complete Smoke OK ({dev})! Params={n_params:.2f}M | L2R={tuple(l2r_lg.shape)} | Floor={tuple(fl_lg.shape)} | Counts={tuple(p_cnt.shape)} | BidirBeams={len(ranked)} | Time={time.time()-t0:.2f}s")
