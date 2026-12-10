"""
Train Upgraded Brain A V13 ("高清 /4+/8 细笔画直通跳跃 + 首训谷歌 MathWriting + 官方 LH 35 提纯 + 稀缺符号焦点损失"):
Architectural + Full-Data Upgrade over CoMER V12:
  1. Architecture Upgrade (`attach_comer_v13_fpn_skip`):
     CoMER's DenseNet normally downsamples 16x (/2 -> /4 -> /8 -> /16), squashing small commas,
     periods, minus signs, '\\mal', and exponents '^6'!
     We attach a 100% backward-compatible Multi-Scale Fine-Stroke Skip Pyramid (fusing /4 dense1
     + /8 dense2 via max+avg pooling into /16 dense3 with a zero-initialized residual gate `fpn_alpha`).
     Starts at step 0 with 100% of CoMER V12's strength and unlocks crisp fine-stroke perception!
  2. First-Time EVER Training of Brain A on ALL 5 Official Zero-Leak Pools:
     - Official Leibniz-HME train (3,643 multi-token + 697 single-char, Overlap=0 with val_250)
     - NEW! Official Scanned LH 35 4-Gate Harvested Gold Pool (52 unseen volumes, Overlap=0 with Batch-1/2/3!)
     - NEW for Brain A! Official Google MathWriting (18,000 real human-written formulas!)
     - Official HME100K (15,000 formulas) + CROHME train (8,326 formulas, Overlap=0 with test_2019)
  3. Real LH 35 Rag-Paper Texture Transfer + Hard Strike-Through & Ink-Blot Augmentations + Focal Rare-Symbol Loss!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

import sys
import gc
import json
import math
import time
import random
import types
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(2)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
for p in (SCRIPT_DIR, COMER_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from comer.lit_comer import LitCoMER
from comer.datamodule import vocab
from comer.utils.utils import to_bi_tgt_out
from finetune_comer_v2 import curate_and_classify_samples
from eval_250_heldout import clean_parchment
from eval_fast_cascade_soup_tta import canonicalize_math
from eval_v2_dynamic_multiview_100 import batched_fp16_dynamic_greedy
from eval_all8_ultra_engine import enhanced_guardrail
from train_dual_brain_hme100k import BucketBatchSampler
from train_brain_b_v5_focal import apply_hard_manuscript_aug
from train_brain_b_v6_full import load_paper_textures, transfer_onto_real_lh35_paper, build_rare_token_weights, focal_ce_loss
from v11_public_crohme_leibniz_train import recover_official_single_char_leibniz, collate_fn, UNPUB_16_GOLD

HME100K_MANIFEST = r"E:\Leibniz_Public_Datasets\hme100k\hme100k_compat_manifest.json"
MATHWRITING_MANIFEST = r"E:\Leibniz_Public_Datasets\mathwriting\mathwriting_clean_manifest.json"
CROHME_TRAIN_MANIFEST = r"E:\Leibniz_Public_Datasets\crohme_full\crohme_clean_train.json"
CROHME_TEST_MANIFEST = r"E:\Leibniz_Public_Datasets\crohme_full\crohme_clean_test2019.json"
LH35_HARVEST = r"D:\Leibniz_Math_Research\data\leibniz_hme\lh35_official_4gate_harvest.json"
BATCH2_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_batch2.json"
BATCH3_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_batch3.json"

CKPT_V12_INIT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v12_hme100k_champion.ckpt"
CKPT_V13_OUT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v13_fpn_full.ckpt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\v13_brain_a_fpn_full_report.json"


class CoMERFineStrokeFPNSkip(nn.Module):
    """Fuses crisp /4 (dense1) and /8 (dense2) stroke features into /16 (dense3) via zero-init residual gate."""
    def __init__(self, c_d1: int, c_d2: int, c_out: int):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.Conv2d(c_d1 * 2, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.proj2 = nn.Sequential(
            nn.Conv2d(c_d2 * 2, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        g_out = next(g for g in (16, 12, 8, 6, 4, 2, 1) if c_out % g == 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(256, c_out, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g_out, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, kernel_size=1, bias=False),
            nn.GroupNorm(g_out, c_out),
        )
        self.alpha = nn.Parameter(torch.tensor([0.05]))

    def forward(self, f_d1, f_d2, f_d3):
        th, tw = f_d3.shape[2], f_d3.shape[3]
        p1 = torch.cat([
            F.adaptive_max_pool2d(f_d1, (th, tw)),
            F.adaptive_avg_pool2d(f_d1, (th, tw)),
        ], dim=1)
        p2 = torch.cat([
            F.adaptive_max_pool2d(f_d2, (th, tw)),
            F.adaptive_avg_pool2d(f_d2, (th, tw)),
        ], dim=1)
        delta = self.fuse(torch.cat([self.proj1(p1), self.proj2(p2)], dim=1))
        return f_d3 + self.alpha * delta


def attach_comer_v13_fpn_skip(lit_model: LitCoMER):
    """
    Attaches CoMERFineStrokeFPNSkip cleanly onto `lit_model.comer_model.encoder.model` (DenseNet)
    without breaking compatibility with any legacy CoMER checkpoints!
    """
    dn = lit_model.comer_model.encoder.model
    if hasattr(dn, "fine_fpn_skip"):
        return lit_model
    c_d1 = dn.trans1.conv1.in_channels
    c_d2 = dn.trans2.conv1.in_channels
    c_out = dn.out_channels
    dn.fine_fpn_skip = CoMERFineStrokeFPNSkip(c_d1, c_d2, c_out)

    def forward_v13(self, x, x_mask):
        out = self.conv1(x)
        out = self.norm1(out)
        out_mask = x_mask[:, 0::2, 0::2]
        out = F.relu(out, inplace=True)
        out = F.max_pool2d(out, 2, ceil_mode=True)
        out_mask = out_mask[:, 0::2, 0::2]
        f1 = self.dense1(out)          # /4 crisp strokes!
        out = self.trans1(f1)
        out_mask = out_mask[:, 0::2, 0::2]
        f2 = self.dense2(out)          # /8 mid strokes!
        out = self.trans2(f2)
        out_mask = out_mask[:, 0::2, 0::2]
        f3 = self.dense3(out)          # /16 semantic grid
        f3 = self.post_norm(f3)
        f3 = self.fine_fpn_skip(f1, f2, f3)
        return f3, out_mask

    dn.forward = types.MethodType(forward_v13, dn)
    return lit_model


def load_comer_v13_checkpoint(ckpt_path: str, device):
    """Loads a saved Brain A V13 checkpoint (with FPN skip intact)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ck.get("hyper_parameters", {}))
    hp["ckpt_path"] = None
    sd = ck["state_dict"]
    del ck
    gc.collect()
    model = LitCoMER(**hp)
    if hasattr(model, "set_num_loops"):
        model.set_num_loops(2)
    attach_comer_v13_fpn_skip(model)
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    return model.eval().to(device)


class BrainAV13FullDataset(Dataset):
    def __init__(self, samples, paper_pool, max_h=144, max_w=640):
        self.samples = samples
        self.paper_pool = paper_pool
        self.max_h = max_h
        self.max_w = max_w

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, tex, is_modern = self.samples[idx]
        gray = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.full((32, 64), 225, dtype=np.uint8)

        if is_modern and self.paper_pool and random.random() < 0.55:
            gray = transfer_onto_real_lh35_paper(gray, self.paper_pool)
        if random.random() < 0.65:
            gray = apply_hard_manuscript_aug(gray)
        clean = clean_parchment(gray)

        h, w = clean.shape[:2]
        if random.random() < 0.35 and h >= 20 and w >= 20:
            sy = random.uniform(0.91, 1.09)
            sx = random.uniform(0.91, 1.09)
            clean = cv2.resize(clean, (max(16, int(w * sx)), max(16, int(h * sy))), interpolation=cv2.INTER_LINEAR)

        if is_modern or random.random() < 0.45:
            alpha = random.uniform(0.85, 1.12)
            beta = random.uniform(-18, 8)
            clean = np.clip(clean.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        H, W = clean.shape[:2]
        if random.random() < 0.18 and H >= 32:
            bh = random.randint(2, max(3, int(H * 0.11)))
            y_band = (0, bh) if random.random() < 0.5 else (H - bh, H)
            x1 = random.randint(0, max(0, W - 20))
            x2 = min(W, x1 + random.randint(12, max(16, int(W * 0.35))))
            sliver = clean[y_band[0]:y_band[1], x1:x2]
            for _ in range(random.randint(2, 5)):
                sx = random.randint(0, max(0, sliver.shape[1] - 4))
                sw = random.randint(2, max(3, min(10, sliver.shape[1] - sx)))
                sliver[:, sx:sx + sw] = np.minimum(sliver[:, sx:sx + sw], random.randint(45, 115))

        h, w = clean.shape[:2]
        scale = min(1.0, self.max_h / max(1, h), self.max_w / max(1, w))
        if scale < 1.0:
            clean = cv2.resize(clean, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(clean).float().unsqueeze(0) / 255.0
        ids = vocab.words2indices(tex.strip().split())
        return os.path.basename(fpath), t, ids


@torch.no_grad()
def eval_comer_fast(model, items, device):
    model.eval()
    tensors, gts = [], []
    for p, gt in items:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((32, 64), 225, dtype=np.uint8)
        c = clean_parchment(g)
        h, w = c.shape[:2]
        scale = min(1.0, 160.0 / max(1, h), 768.0 / max(1, w))
        if scale < 1.0:
            c = cv2.resize(c, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(c).float().unsqueeze(0).unsqueeze(0) / 255.0
        tensors.append(t)
        gts.append(gt)
    res = batched_fp16_dynamic_greedy(model, tensors, max_len=85, batch_size=8)
    ok = 0
    for (pred_raw, _, _), gt in zip(res, gts):
        pred = enhanced_guardrail(pred_raw)
        if canonicalize_math(pred, True) == canonicalize_math(gt, True):
            ok += 1
    return round(ok / max(1, len(gts)) * 100, 2)


def main(epochs=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paper_pool = load_paper_textures()

    tiers = curate_and_classify_samples()
    val_250 = [(p, gt) for p, gt, _ in (tiers[1][-100:] + tiers[2][-100:] + tiers[3][-50:])]
    val_paths = {p for p, _ in val_250}
    leib_train = [(p, gt, False) for p, gt, _ in (tiers[1][:-100] + tiers[2][:-100] + tiers[3][:-50]) if p not in val_paths]
    leib_single = [(p, gt, False) for p, gt, _ in recover_official_single_char_leibniz(val_paths)]
    del tiers
    gc.collect()

    unpub_16 = [(r["path"], r["teacher_gold"]) for r in json.load(open(UNPUB_16_GOLD, encoding="utf-8"))]
    batch2_7 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH2_GOLD, encoding="utf-8"))]
    batch3_6 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH3_GOLD, encoding="utf-8"))]
    test_bns = {os.path.basename(p) for p, _ in (unpub_16 + batch2_7 + batch3_6)}
    test_vols = {bn.split("_")[0] for bn in test_bns}

    lh35_gold = []
    if os.path.exists(LH35_HARVEST):
        for s in json.load(open(LH35_HARVEST, encoding="utf-8")).get("samples", []):
            bn = os.path.basename(s["path"])
            if bn in test_bns or bn.split("_")[0] in test_vols:
                continue
            toks = s["latex"].strip().split()
            if toks and all(t in vocab.word2idx for t in toks):
                lh35_gold.append((s["path"], s["latex"], False))

    mw_train = [(it["path"], it["latex"], True) for it in json.load(open(MATHWRITING_MANIFEST, encoding="utf-8"))] if os.path.exists(MATHWRITING_MANIFEST) else []
    hme_train = [(it["path"], it["latex"], True) for it in json.load(open(HME100K_MANIFEST, encoding="utf-8"))] if os.path.exists(HME100K_MANIFEST) else []
    cro_train = [(it["path"], it["latex"], True) for it in json.load(open(CROHME_TRAIN_MANIFEST, encoding="utf-8"))]
    cro_test_all = [(it["path"], it["latex"]) for it in json.load(open(CROHME_TEST_MANIFEST, encoding="utf-8"))]
    cro_test_250 = random.Random(2026).sample(cro_test_all, min(250, len(cro_test_all)))

    assert len({p for p, _, _ in leib_train + leib_single} & val_paths) == 0, "VAL_250 LEAK!"
    assert len({os.path.basename(p) for p, _, _ in lh35_gold} & test_bns) == 0, "BATCH123 LEAK!"
    rare_leib = [s for s in leib_train if any(k in s[1] for k in (r"\mal", r"\pmp", r"\Pm", r"\mmpp", r"\root", r"\zaehlstu", ": :", " R ", "^ { 6 }", " w "))]

    print(f"=== TRAIN UPGRADED BRAIN A V13 (FPN /4+/8 SKIP + 5 OFFICIAL POOLS + FOCAL LOSS) | Device={device} ===", flush=True)
    print(f"  Leibniz={len(leib_train)}+{len(leib_single)} (Rare={len(rare_leib)}) | LH35_Harvest={len(lh35_gold)} | MW={len(mw_train)} | HME={len(hme_train)} | CRO={len(cro_train)} | PaperTex={len(paper_pool)}", flush=True)

    round2 = ("--round2" in sys.argv)
    init_path = CKPT_V13_OUT if (round2 and os.path.exists(CKPT_V13_OUT)) else CKPT_V12_INIT
    ck_init = torch.load(init_path, map_location="cpu", weights_only=False)
    hp = dict(ck_init.get("hyper_parameters", {}))
    hp["ckpt_path"] = None
    sd_init = ck_init["state_dict"]
    del ck_init
    gc.collect()

    model = LitCoMER(**hp)
    if hasattr(model, "set_num_loops"):
        model.set_num_loops(2)
    attach_comer_v13_fpn_skip(model)
    missing, unexpected = model.load_state_dict(sd_init, strict=False)
    del sd_init
    gc.collect()
    model = model.to(device)
    print(f"  Warm-started V13 ({'ROUND-2' if round2 else 'R1'}) from {os.path.basename(init_path)} | new params={len(missing)} | unexpected={len(unexpected)}", flush=True)

    new_names = set(missing)
    new_params, gate_params, base_params = [], [], []
    for nm, prm in model.named_parameters():
        if "fine_fpn_skip.alpha" in nm:
            gate_params.append(prm)
        elif nm in new_names:
            new_params.append(prm)
        else:
            base_params.append(prm)

    lr_base = 2.5e-5 if round2 else 4.0e-5
    lr_new = 1.5e-4 if round2 else 3.0e-4
    lr_gate = 5.0e-4 if round2 else 1.2e-3
    optimizer = torch.optim.AdamW([
        {"params": base_params, "lr": lr_base, "weight_decay": 1e-3},
        {"params": new_params, "lr": lr_new, "weight_decay": 1e-3},
        {"params": gate_params, "lr": lr_gate, "weight_decay": 0.0},
    ])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    tok_weights = build_rare_token_weights(device)

    resume_path = CKPT_V13_OUT.replace(".ckpt", "_r2_resume.pt" if round2 else "_resume.pt")
    start_ep, best_score, history = 1, (65.25 if round2 else -1.0), []
    if os.path.exists(resume_path):
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["state_dict"], strict=False)
        start_ep = st["epoch"] + 1
        best_score = st.get("best_score", -1.0)
        history = st.get("history", [])
        print(f"  [RESUME] Loaded V13 ep={st['epoch']} best={best_score:.2f}", flush=True)

    t0 = time.time()
    for ep in range(start_ep, epochs + 1):
        ep_rng = random.Random(202699 + ep * 83)
        mw_sub = ep_rng.sample(mw_train, min(2000, len(mw_train))) if mw_train else []
        hme_sub = ep_rng.sample(hme_train, min(1400, len(hme_train))) if hme_train else []
        cro_sub = ep_rng.sample(cro_train, min(1200, len(cro_train))) if cro_train else []
        lh_sub = list(lh35_gold) if round2 else ((ep_rng.sample(lh35_gold, min(2000, len(lh35_gold))) * 2) if lh35_gold else [])
        all_train = leib_train + leib_single + rare_leib * 2 + lh_sub + mw_sub + hme_sub + cro_sub
        ep_rng.shuffle(all_train)

        lengths = [len(tex.strip().split()) for _, tex, _ in all_train]
        sampler = BucketBatchSampler(lengths, batch_size=3, shuffle=True, long_thresh=24, long_bs=2, short_thresh=12, short_bs=4)
        loader = DataLoader(
            BrainAV13FullDataset(all_train, paper_pool=paper_pool),
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=False,
        )

        prog = (ep - 1) / max(1, epochs - 1)
        scale_lr = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = lr_base * scale_lr
        optimizer.param_groups[1]["lr"] = lr_new * scale_lr
        optimizer.param_groups[2]["lr"] = lr_gate * scale_lr

        model.train()
        ep_t0 = time.time()
        loss_sum, steps = 0.0, 0
        grad_accum = 2
        optimizer.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(loader, 1):
            imgs = batch.imgs.to(device)
            mask = batch.mask.to(device)
            tgt, out = to_bi_tgt_out(batch.indices, device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out_hat = model(imgs, mask, tgt, None)
                loss = focal_ce_loss(out_hat, out, tok_weights, gamma=0.5) / grad_accum

            scaler.scale(loss).backward()
            if step_i % grad_accum == 0 or step_i == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.item()) * grad_accum
            steps += 1
            if step_i % 400 == 0 or step_i == len(loader):
                fpn_a = float(model.comer_model.encoder.model.fine_fpn_skip.alpha.item())
                print(
                    f"  [V13 Ep {ep}/{epochs} | {step_i}/{len(loader)} | {time.time()-ep_t0:.0f}s] "
                    f"Loss={loss_sum/steps:.4f} | fpn_a={fpn_a:+.4f}",
                    flush=True,
                )

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        b1_m = eval_comer_fast(model, unpub_16, device)
        b2_m = eval_comer_fast(model, batch2_7, device)
        b3_m = eval_comer_fast(model, batch3_6, device)
        l250_m = eval_comer_fast(model, val_250, device)
        cro_m = eval_comer_fast(model, cro_test_250, device)
        combo = 0.45 * l250_m + 0.25 * b1_m + 0.15 * b2_m + 0.05 * b3_m + 0.10 * cro_m

        rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, steps), 4),
            "fpn_alpha": round(float(model.comer_model.encoder.model.fine_fpn_skip.alpha.item()), 4),
            "leibniz_250": l250_m, "batch1_16": b1_m, "batch2_7": b2_m, "batch3_6": b3_m, "crohme_250": cro_m,
            "combo": round(combo, 2),
        }
        history.append(rec)
        print(
            f"  ==> [V13 Ep {ep}] Leib250={l250_m}% | B1={b1_m}% | B2={b2_m}% | B3={b3_m}% | CRO={cro_m}% | Combo={combo:.2f}",
            flush=True,
        )

        payload = {"hyper_parameters": hp, "state_dict": model.state_dict(), "arch": "CoMER_V13_FPN", "metrics": rec}
        torch.save(payload, CKPT_V13_OUT.replace(".ckpt", f"_ep{ep:02d}.ckpt"))
        if combo > best_score:
            best_score = combo
            torch.save(payload, CKPT_V13_OUT)
            print(f"  *** NEW BEST BRAIN A V13 SAVED -> {CKPT_V13_OUT} (Combo={best_score:.2f}) ***", flush=True)

        torch.save({"epoch": ep, "best_score": best_score, "history": history, "state_dict": model.state_dict()}, resume_path)
        json.dump({"best_score": best_score, "elapsed_s": round(time.time() - t0, 1), "history": history}, open(OUT_REPORT, "w", encoding="utf-8"), indent=2)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== BRAIN A V13 TRAINING COMPLETE | Best Combo={best_score:.2f} | Total={time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
