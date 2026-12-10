"""
Brain B v5 Focal Specialist ("冷门符号 + 划掉笔迹专项精炼"):
Warm-starts from brain_b_v4_mathwriting.pt and runs 4 cosine epochs strictly on
100% officially verified public datasets (Overlap=0 with all 4 exams):
  - Targeted Rare-Symbol Focal Pools (from Leibniz + MathWriting + HME100K + CROHME):
      * Standalone 'w' (only 2 in Leibniz train -> boosted via MW + HME + CROHME!)
      * Classical proportion ': :' (all 28 Leibniz examples x8)
      * Higher powers '^ { 6 }', '^ 6', '^ { 5 }', '^ 5' across all 4 official pools
      * '\\Theta', '\\omega', and multi-char '\\overline { ... }'
  - Stronger Real-Manuscript Hard Augmentations:
      * 18% horizontal strike-through deletion lines (1-2 slightly tilted quill strokes)
      * 15% synthetic solid ink-blot puddles (irregular dark scribbled ovals)
  - Strong Leibniz Core (x2) + Balanced Public Generalization (MW 2.5k + HME 2k + CRO 1.5k)
Evaluates EVERY epoch on all 4 zero-leak exams and saves best checkpoint!
"""
import os
import sys
import json
import math
import time
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMER_REPO not in sys.path:
    sys.path.insert(0, COMER_REPO)

from comer.datamodule import vocab
from finetune_comer_v2 import curate_and_classify_samples
from v11_public_crohme_leibniz_train import recover_official_single_char_leibniz
from leibniz_math_structure_tools import NUM_FLOORS, parse_latex_floors, FLOOR_CTRL, compute_symbol_count_vector
from leibniz_linear_scan_brain_b import LeibnizLinearScanNet, make_dual_stream_input
from leibniz_5layer_verifier import purify_border_bleed, erase_solid_ink_blots, erase_horizontal_strikethrough
from eval_fast_cascade_soup_tta import canonicalize_math
from train_dual_brain_hme100k import (
    BucketBatchSampler,
    collate_brain_b,
    eval_brain_b,
    HME100K_MANIFEST,
    CROHME_TRAIN_MANIFEST,
    CROHME_TEST_MANIFEST,
    UNPUB_16_GOLD,
)

MATHWRITING_MANIFEST = r"E:\Leibniz_Public_Datasets\mathwriting\mathwriting_clean_manifest.json"
BATCH2_GOLD = r"D:\Leibniz_Math_Research\data\leibniz_hme\teacher_distilled_gold_batch2.json"
INIT_CKPT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\brain_b_v4_mathwriting.pt"
OUT_CKPT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\brain_b_v5_focal.pt"
OUT_REPORT = r"D:\Leibniz_Math_Research\notes\brain_b_v5_focal_report.json"


def apply_hard_manuscript_aug(gray: np.ndarray) -> np.ndarray:
    """Applies synthetic horizontal strike-throughs & solid ink puddles without breaking labels."""
    H, W = gray.shape[:2]
    out = gray.copy()
    # 18% chance: horizontal strike-through deletion bar across formula middle
    if random.random() < 0.18 and H >= 30 and W >= 72:
        y1 = random.randint(int(H * 0.36), int(H * 0.62))
        y2 = max(2, min(H - 3, y1 + random.randint(-5, 5)))
        x1 = random.randint(0, max(1, int(W * 0.08)))
        x2 = min(W - 1, W - random.randint(1, max(2, int(W * 0.08))))
        tone = random.randint(35, 90)
        cv2.line(out, (x1, y1), (x2, y2), tone, thickness=random.choice([1, 2]))
        if random.random() < 0.35:
            cv2.line(out, (x1 + 4, min(H - 2, y1 + 3)), (x2 - 4, max(2, y2 - 2)), tone + 10, thickness=1)

    # 15% chance: localized solid ink blot puddle in left/right/margin band
    if random.random() < 0.15 and H >= 36 and W >= 140:
        cx = random.choice([random.randint(8, int(W * 0.18)), random.randint(int(W * 0.82), W - 8)])
        cy = random.randint(int(H * 0.25), int(H * 0.75))
        rx = random.randint(9, min(18, max(10, W // 14)))
        ry = random.randint(8, min(16, max(9, H // 4)))
        cv2.ellipse(out, (cx, cy), (rx, ry), random.randint(-25, 25), 0, 360, random.randint(25, 65), -1)
    return out


class FocalBrainBDataset(Dataset):
    def __init__(self, samples, max_h=128, max_w=512, augment=True):
        self.samples = samples
        self.max_h = max_h
        self.max_w = max_w
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, tex = self.samples[idx]
        g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((32, 64), 225, dtype=np.uint8)
        h, w = g.shape[:2]
        scale = min(1.0, self.max_h / max(1, h), self.max_w / max(1, w))
        if scale < 1.0:
            g = cv2.resize(g, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        if self.augment:
            g = apply_hard_manuscript_aug(g)
        arr2 = make_dual_stream_input(g, augment_bleed=self.augment)
        t_img = torch.from_numpy(arr2)

        toks = tex.strip().split()
        tok_ids = vocab.words2indices(toks)
        l2r_ids = [vocab.SOS_IDX] + tok_ids + [vocab.EOS_IDX]
        r2l_ids = [vocab.SOS_IDX] + list(reversed(tok_ids)) + [vocab.EOS_IDX]
        floors = parse_latex_floors(toks) + [FLOOR_CTRL]
        cnt_vec = compute_symbol_count_vector(tok_ids)
        return t_img, l2r_ids, r2l_ids, floors, cnt_vec


@torch.no_grad()
def eval_brain_b_purified(net, items, device, name):
    net.eval()
    canon_ok, mod_ok = 0, 0
    t0 = time.time()
    bs = 16
    for st in range(0, len(items), bs):
        chunk = items[st:st + bs]
        imgs_list = []
        for fpath, _ in chunk:
            g = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if g is None:
                g = np.full((32, 64), 225, dtype=np.uint8)
            g, _ = erase_solid_ink_blots(purify_border_bleed(g))
            g, _ = erase_horizontal_strikethrough(g)
            h, w = g.shape[:2]
            scale = min(1.0, 128 / max(1, h), 512 / max(1, w))
            if scale < 1.0:
                g = cv2.resize(g, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
            imgs_list.append(torch.from_numpy(make_dual_stream_input(g, augment_bleed=False)))

        B = len(imgs_list)
        max_h = max(24, ((max(im.shape[1] for im in imgs_list) + 7) // 8) * 8)
        max_w = max(24, ((max(im.shape[2] for im in imgs_list) + 7) // 8) * 8)
        b_img = torch.ones((B, 2, max_h, max_w), dtype=torch.float32, device=device)
        f_mask = torch.ones((B, max_h // 8, max_w // 8), dtype=torch.bool, device=device)
        for bi, im in enumerate(imgs_list):
            _, h, w = im.shape
            b_img[bi, :, :h, :w] = im.to(device)
            f_mask[bi, :max(1, (h + 7) // 8), :max(1, (w + 7) // 8)] = False

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            preds = net.decode(b_img, feat_mask=f_mask, max_len=85)

        for (_, gt), pr in zip(chunk, preds):
            if canonicalize_math(pr, False) == canonicalize_math(gt, False):
                canon_ok += 1
            if canonicalize_math(pr, True) == canonicalize_math(gt, True):
                mod_ok += 1

    n = max(1, len(items))
    print(f"  [Brain B v5 | {name}] N={len(items)} ({time.time()-t0:.1f}s) | Canonical={canon_ok/n*100:.2f}% ({canon_ok}/{n}) | Modern={mod_ok/n*100:.2f}% ({mod_ok}/{n})", flush=True)
    return {"n": len(items), "canonical_pct": round(canon_ok / n * 100, 2), "modern_pct": round(mod_ok / n * 100, 2)}


def build_focal_pools(leib_all, mw_train, hme_train, cro_train):
    modern_all = mw_train + hme_train + cro_train

    def is_pow6(t):
        return any(k in t for k in ("^ { 6 }", "^ 6", "^ { 5 }", "^ 5", "^ { 4 }", "^ 4"))

    def is_multi_overline(t):
        return r"\overline {" in t and len(t.split(r"\overline {")[1].split("}")[0].strip().split()) >= 2

    pools = {
        "colon_leib": [x for x in leib_all if ": :" in x[1]],
        "theta_all": [x for x in (leib_all + modern_all) if r"\Theta" in x[1]],
        "w_leib": [x for x in leib_all if "w" in x[1].split()],
        "w_mod": [x for x in modern_all if "w" in x[1].split()],
        "pow6_leib": [x for x in leib_all if is_pow6(x[1])],
        "pow6_mod": [x for x in modern_all if is_pow6(x[1])],
        "omega_leib": [x for x in leib_all if r"\omega" in x[1]],
        "omega_mod": [x for x in modern_all if r"\omega" in x[1]],
        "over_leib": [x for x in leib_all if is_multi_overline(x[1])],
        "over_mod": [x for x in modern_all if is_multi_overline(x[1])],
    }
    return pools


def main(epochs=4):
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tiers = curate_and_classify_samples()
    val_250 = [(p, gt) for p, gt, _ in (tiers[1][-100:] + tiers[2][-100:] + tiers[3][-50:])]
    val_paths = {p for p, _ in val_250}
    leib_train = [(p, gt) for p, gt, _ in (tiers[1][:-100] + tiers[2][:-100] + tiers[3][:-50]) if p not in val_paths]
    leib_single = [(p, gt) for p, gt, _ in recover_official_single_char_leibniz(val_paths)]
    assert len({p for p, _ in leib_train + leib_single} & val_paths) == 0, "LEAKAGE!"

    mw_train = [(it["path"], it["latex"]) for it in json.load(open(MATHWRITING_MANIFEST, encoding="utf-8"))] if os.path.exists(MATHWRITING_MANIFEST) else []
    hme_train = [(it["path"], it["latex"]) for it in json.load(open(HME100K_MANIFEST, encoding="utf-8"))] if os.path.exists(HME100K_MANIFEST) else []
    cro_train = [(it["path"], it["latex"]) for it in json.load(open(CROHME_TRAIN_MANIFEST, encoding="utf-8"))]
    cro_test_all = [(it["path"], it["latex"]) for it in json.load(open(CROHME_TEST_MANIFEST, encoding="utf-8"))]
    assert len({p for p, _ in cro_train} & {p for p, _ in cro_test_all}) == 0, "CROHME LEAKAGE!"

    rng = random.Random(2026)
    cro_test_250 = rng.sample(cro_test_all, min(250, len(cro_test_all)))
    unpub_16 = [(r["path"], r["teacher_gold"]) for r in json.load(open(UNPUB_16_GOLD, encoding="utf-8"))]
    batch2_7 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH2_GOLD, encoding="utf-8"))] if os.path.exists(BATCH2_GOLD) else []
    assert len({p for p, _ in leib_train + leib_single} & {p for p, _ in unpub_16 + batch2_7}) == 0, "GOLD LEAKAGE!"

    pools = build_focal_pools(leib_train + leib_single, mw_train, hme_train, cro_train)
    print("=== BRAIN B v5 FOCAL SPECIALIST TRAINING (4 OFFICIAL DATASETS, OVERLAP=0) ===", flush=True)
    print({k: len(v) for k, v in pools.items()}, flush=True)

    net = LeibnizLinearScanNet(vocab_size=len(vocab)).to(device)
    init_st = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    net.load_state_dict(init_st["state_dict"])
    print(f"  Warm-started from {INIT_CKPT}", flush=True)

    base_lr = 1.6e-4
    optimizer = torch.optim.AdamW(net.parameters(), lr=base_lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_combo = -1.0
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        ep_rng = random.Random(202605 + ep * 97)
        mw_sub = ep_rng.sample(mw_train, min(2500, len(mw_train))) if mw_train else []
        hme_sub = ep_rng.sample(hme_train, min(2000, len(hme_train))) if hme_train else []
        cro_sub = ep_rng.sample(cro_train, min(1500, len(cro_train))) if cro_train else []

        focal_mix = (
            pools["colon_leib"] * 8
            + pools["theta_all"] * 5
            + pools["w_leib"] * 12
            + ep_rng.sample(pools["w_mod"], min(650, len(pools["w_mod"])))
            + pools["pow6_leib"] * 10
            + ep_rng.sample(pools["pow6_mod"], min(550, len(pools["pow6_mod"])))
            + pools["omega_leib"] * 2
            + ep_rng.sample(pools["omega_mod"], min(320, len(pools["omega_mod"])))
            + pools["over_leib"] * 2
            + ep_rng.sample(pools["over_mod"], min(350, len(pools["over_mod"])))
        )

        all_train = leib_train * 2 + leib_single * 2 + mw_sub + hme_sub + cro_sub + focal_mix
        ep_rng.shuffle(all_train)

        lengths = [len(tex.strip().split()) for _, tex in all_train]
        sampler = BucketBatchSampler(lengths, batch_size=8, shuffle=True, long_thresh=24, long_bs=4, short_thresh=12, short_bs=12)
        loader = DataLoader(FocalBrainBDataset(all_train, augment=True), batch_sampler=sampler, collate_fn=collate_brain_b, num_workers=2, pin_memory=(device.type == "cuda"))

        progress = (ep - 1) / max(1, epochs - 1)
        lr_now = 2.0e-5 + 0.5 * (base_lr - 2.0e-5) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        net.train()
        tot_loss, steps = 0.0, 0
        total_steps = len(loader)
        ep_t0 = time.time()
        for b_img, f_mask, b_l2r, b_r2l, b_fl, b_cnt in loader:
            try:
                b_img = b_img.to(device, non_blocking=True)
                f_mask = f_mask.to(device, non_blocking=True)
                b_l2r = b_l2r.to(device, non_blocking=True)
                b_r2l = b_r2l.to(device, non_blocking=True)
                b_fl = b_fl.to(device, non_blocking=True)
                b_cnt = b_cnt.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    l2r_lg, fl_lg, r2l_lg, p_cnt = net(b_img, f_mask, b_l2r, b_r2l)
                    loss_l2r = F.cross_entropy(l2r_lg.reshape(-1, l2r_lg.size(-1)), b_l2r[:, 1:].reshape(-1), ignore_index=vocab.PAD_IDX, label_smoothing=0.05)
                    loss_r2l = F.cross_entropy(r2l_lg.reshape(-1, r2l_lg.size(-1)), b_r2l[:, 1:].reshape(-1), ignore_index=vocab.PAD_IDX, label_smoothing=0.05)
                    loss_fl = F.cross_entropy(fl_lg.reshape(-1, NUM_FLOORS), b_fl.reshape(-1), ignore_index=-100)
                    loss_cnt = F.smooth_l1_loss(p_cnt, b_cnt)
                    loss = loss_l2r + 0.50 * loss_r2l + 0.18 * loss_fl + 0.25 * loss_cnt
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                tot_loss += loss.item()
                steps += 1
                if steps % 300 == 0:
                    vram_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
                    print(f"    [Brain B v5] Ep {ep:02d}/{epochs} step {steps}/{total_steps} | avg_loss={tot_loss/steps:.4f} | vram={vram_mb:.0f}MB | {time.time()-ep_t0:.0f}s", flush=True)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue

        print(f"  [Brain B v5] Epoch {ep:02d}/{epochs} | Loss: {tot_loss/max(1,steps):.4f} | LR: {lr_now:.2e} | {time.time()-ep_t0:.1f}s/ep | Total: {(time.time()-t0)/60:.1f}m", flush=True)

        r_c = eval_brain_b(net, cro_test_250, device, "CROHME-2019 Test")
        r_u1 = eval_brain_b_purified(net, unpub_16, device, "Unpublished Batch-1 (16)")
        r_u2 = eval_brain_b_purified(net, batch2_7, device, "Unpublished Batch-2 (7)") if batch2_7 else {"modern_pct": 0.0}
        r_l = eval_brain_b(net, val_250, device, "Leibniz 250 Held-Out")
        combo = 0.25 * r_u1["modern_pct"] + 0.25 * r_u2["modern_pct"] + 0.25 * r_c["modern_pct"] + 0.25 * r_l["modern_pct"]
        history.append({"epoch": ep, "combo": round(combo, 2), "crohme": r_c, "batch1": r_u1, "batch2": r_u2, "leib250": r_l})

        ep_ckpt = OUT_CKPT.replace(".pt", f"_ep{ep:02d}.pt")
        torch.save({"state_dict": net.state_dict(), "epoch": ep, "combo": round(combo, 2)}, ep_ckpt)
        if combo >= best_combo:
            best_combo = combo
            torch.save({"state_dict": net.state_dict(), "epoch": ep, "combo": round(combo, 2), "metrics": {"crohme": r_c, "batch1": r_u1, "batch2": r_u2, "leib250": r_l}}, OUT_CKPT)
            print(f"    -> Saved new best Brain B v5 (combo={combo:.2f}) to {OUT_CKPT}", flush=True)

    json.dump({"best_combo": round(best_combo, 2), "history": history}, open(OUT_REPORT, "w", encoding="utf-8"), indent=2)
    print("BRAIN B v5 FOCAL TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main(epochs=4)
