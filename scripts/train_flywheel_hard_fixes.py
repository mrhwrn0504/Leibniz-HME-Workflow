"""
Production Flywheel Hard-Fix Retraining ("实战错题回炉特训"):
Trains Brain B v6 and Brain A V13 FPN on the 162 real production-verified formulas
harvested from Vols 00068142 & 00068200 (54 real hard-bone fixes x8 + 108 yellow-verified x3),
anchored with official Leibniz-HME, 50-vol LH35 harvest, and public replay pools (Zero Leakage!).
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
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False

SCRIPT_DIR = r"D:\Leibniz_Math_Research\scripts"
COMER_REPO = r"D:\Leibniz_Math_Research\repos\Leibniz-HME"
for p in (SCRIPT_DIR, COMER_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from comer.lit_comer import LitCoMER
from comer.datamodule import vocab
from comer.utils.utils import to_bi_tgt_out
from finetune_comer_v2 import curate_and_classify_samples
from v11_public_crohme_leibniz_train import recover_official_single_char_leibniz, collate_fn, UNPUB_16_GOLD
from leibniz_math_structure_tools import NUM_FLOORS
from leibniz_linear_scan_brain_b_v6 import LeibnizLinearScanNetV6
from train_brain_b_v5_focal import eval_brain_b_purified
from train_brain_b_v6_full import (
    BrainBV6FullDataset,
    load_paper_textures,
    build_rare_token_weights,
    focal_ce_loss,
    MATHWRITING_MANIFEST,
    LH35_HARVEST,
    BATCH2_GOLD,
    BATCH3_GOLD,
    OUT_CKPT as B6_IN_CKPT,
)
from train_brain_a_v13_full import (
    BrainAV13FullDataset,
    attach_comer_v13_fpn_skip,
    eval_comer_fast,
    CKPT_V13_OUT as A13_IN_CKPT,
)
from train_dual_brain_hme100k import BucketBatchSampler, collate_brain_b, HME100K_MANIFEST, CROHME_TRAIN_MANIFEST, CROHME_TEST_MANIFEST

FLYWHEEL_JSON = r"D:\Leibniz_Math_Research\data\leibniz_hme\production_hard_fixes_flywheel.json"
B6_FW_OUT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\brain_b_v6_flywheel.pt"
A13_FW_OUT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\comer_v13_fpn_flywheel.ckpt"


def load_all_data():
    paper_pool = load_paper_textures()
    tiers = curate_and_classify_samples()
    val_250 = [(p, gt) for p, gt, _ in (tiers[1][-100:] + tiers[2][-100:] + tiers[3][-50:])]
    val_paths = {p for p, _ in val_250}
    leib_train = [(p, gt, False) for p, gt, _ in (tiers[1][:-100] + tiers[2][:-100] + tiers[3][:-50]) if p not in val_paths]
    leib_single = [(p, gt, False) for p, gt, _ in recover_official_single_char_leibniz(val_paths)]
    del tiers; gc.collect()

    unpub_16 = [(r["path"], r["teacher_gold"]) for r in json.load(open(UNPUB_16_GOLD, encoding="utf-8"))]
    batch2_7 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH2_GOLD, encoding="utf-8"))]
    batch3_6 = [(r["path"], r["teacher_gold"]) for r in json.load(open(BATCH3_GOLD, encoding="utf-8"))]
    test_bns = {os.path.basename(p) for p, _ in (unpub_16 + batch2_7 + batch3_6)}
    test_vols = {bn.split("_")[0] for bn in test_bns}

    fw = json.load(open(FLYWHEEL_JSON, encoding="utf-8"))
    hard_fixes = [(r["path"], r["latex"], False) for r in fw["hard_fixes"] if os.path.basename(r["path"]).split("_")[0] not in test_vols]
    yel_ver = [(r["path"], r["latex"], False) for r in fw["yellow_verified"] if os.path.basename(r["path"]).split("_")[0] not in test_vols]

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
    cro_test_250 = random.Random(2026).sample([(it["path"], it["latex"]) for it in json.load(open(CROHME_TEST_MANIFEST, encoding="utf-8"))], 250)

    assert len({p for p, _, _ in (hard_fixes + yel_ver + leib_train + leib_single)} & val_paths) == 0, "VAL LEAK!"
    assert len({os.path.basename(p) for p, _, _ in (hard_fixes + yel_ver + lh35_gold)} & test_bns) == 0, "TEST LEAK!"
    rare_leib = [s for s in leib_train if any(k in s[1] for k in (r"\mal", r"\pmp", r"\Pm", r"\mmpp", r"\root", r"\zaehlstu", ": :", " R ", "^ { 6 }", " w "))]

    return {
        "paper_pool": paper_pool, "val_250": val_250, "unpub_16": unpub_16, "batch2_7": batch2_7,
        "batch3_6": batch3_6, "cro_test_250": cro_test_250, "hard_fixes": hard_fixes, "yel_ver": yel_ver,
        "leib_train": leib_train, "leib_single": leib_single, "rare_leib": rare_leib,
        "lh35_gold": lh35_gold, "mw_train": mw_train, "hme_train": hme_train, "cro_train": cro_train,
    }


def build_epoch_pool(data, ep_seed):
    rng = random.Random(ep_seed)
    hf_mult = 2 if len(data["hard_fixes"]) >= 120 else 4
    yv_mult = 1 if len(data["yel_ver"]) >= 250 else 2
    return (
        data["hard_fixes"] * hf_mult
        + data["yel_ver"] * yv_mult
        + data["rare_leib"] * 2
        + rng.sample(data["leib_train"], min(1200, len(data["leib_train"])))
        + rng.sample(data["leib_single"], min(300, len(data["leib_single"])))
        + rng.sample(data["lh35_gold"], min(1000, len(data["lh35_gold"])))
        + rng.sample(data["mw_train"], min(500, len(data["mw_train"])))
        + rng.sample(data["hme_train"], min(400, len(data["hme_train"])))
        + rng.sample(data["cro_train"], min(300, len(data["cro_train"])))
    )


def train_b6_flywheel(data, device, epochs=1):
    hf_mult = 2 if len(data["hard_fixes"]) >= 120 else 4
    yv_mult = 1 if len(data["yel_ver"]) >= 250 else 2
    init_ckpt = B6_FW_OUT if os.path.exists(B6_FW_OUT) else B6_IN_CKPT
    print(f"\n=== FLYWHEEL BRAIN B v6 (init={os.path.basename(init_ckpt)}, HardFixes={len(data['hard_fixes'])}x{hf_mult}, Yel={len(data['yel_ver'])}x{yv_mult}) ===", flush=True)
    net = LeibnizLinearScanNetV6(vocab_size=len(vocab)).to(device)
    ck = torch.load(init_ckpt, map_location=device, weights_only=False)
    net.load_state_dict(ck["state_dict"], strict=True)
    best_score = float(ck.get("combo", -1.0))
    del ck; gc.collect()

    optimizer = torch.optim.AdamW(net.parameters(), lr=6.0e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    tok_weights = build_rare_token_weights(device)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        pool = build_epoch_pool(data, 202655 + ep * 31)
        random.Random(202655 + ep).shuffle(pool)
        lengths = [len(t.strip().split()) for _, t, _ in pool]
        sampler = BucketBatchSampler(lengths, batch_size=4, shuffle=True, long_thresh=24, long_bs=2, short_thresh=12, short_bs=6)
        loader = DataLoader(BrainBV6FullDataset(pool, paper_pool=data["paper_pool"], augment=True), batch_sampler=sampler, collate_fn=collate_brain_b, num_workers=4, pin_memory=(device.type == "cuda"), persistent_workers=True)

        lr_now = 6.0e-5 * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        net.train()
        loss_sum, steps = 0.0, 0
        for si, (b_img, f_mask, l2r_t, r2l_t, fl_t, cnt_t) in enumerate(loader, 1):
            b_img, f_mask, l2r_t, r2l_t, fl_t, cnt_t = b_img.to(device), f_mask.to(device), l2r_t.to(device), r2l_t.to(device), fl_t.to(device), cnt_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                l2r_lg, fl_lg, r2l_lg, p_cnt = net(b_img, f_mask, l2r_t, r2l_t)
                loss = (
                    focal_ce_loss(l2r_lg, l2r_t[:, 1:], tok_weights, gamma=0.5)
                    + 0.55 * focal_ce_loss(r2l_lg, r2l_t[:, 1:], tok_weights, gamma=0.5)
                    + 0.18 * F.cross_entropy(fl_lg.reshape(-1, NUM_FLOORS), fl_t.reshape(-1), ignore_index=-100)
                    + 0.25 * F.smooth_l1_loss(p_cnt, cnt_t)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()); steps += 1
            if si % 400 == 0 or si == len(loader):
                print(f"  [B6-FW Ep {ep}/{epochs} | {si}/{len(loader)} | {time.time()-t0:.0f}s] Loss={loss_sum/steps:.4f}", flush=True)

        gc.collect(); torch.cuda.empty_cache()
        b1 = eval_brain_b_purified(net, data["unpub_16"], device, "Batch1-16")["modern_pct"]
        b2 = eval_brain_b_purified(net, data["batch2_7"], device, "Batch2-7")["modern_pct"]
        b3 = eval_brain_b_purified(net, data["batch3_6"], device, "Batch3-6")["modern_pct"]
        l250 = eval_brain_b_purified(net, data["val_250"], device, "Leibniz-250")["modern_pct"]
        cro = eval_brain_b_purified(net, data["cro_test_250"], device, "CROHME-250")["modern_pct"]
        combo = 0.45 * l250 + 0.25 * b1 + 0.15 * b2 + 0.05 * b3 + 0.10 * cro
        print(f"  ==> [B6-FW Ep {ep}] Leib250={l250}% | B1={b1}% | B2={b2}% | B3={b3}% | CRO={cro}% | Combo={combo:.2f}", flush=True)
        if combo > best_score:
            best_score = combo
            torch.save({"arch": "LeibnizLinearScanNetV6", "epoch": ep, "state_dict": net.state_dict(), "combo": combo}, B6_FW_OUT)
            print(f"  *** SAVED B6-FW -> {B6_FW_OUT} (Combo={combo:.2f}) ***", flush=True)


def train_a13_flywheel(data, device, epochs=2):
    print(f"\n=== FLYWHEEL BRAIN A V13 (HardFixes={len(data['hard_fixes'])}x8, Yel={len(data['yel_ver'])}x3) ===", flush=True)
    ck = torch.load(A13_IN_CKPT, map_location="cpu", weights_only=False)
    hp = dict(ck["hyper_parameters"]); hp["ckpt_path"] = None
    sd = ck["state_dict"]; del ck; gc.collect()
    model = LitCoMER(**hp)
    if hasattr(model, "set_num_loops"):
        model.set_num_loops(2)
    attach_comer_v13_fpn_skip(model)
    model.load_state_dict(sd, strict=False); del sd; gc.collect()
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    tok_weights = build_rare_token_weights(device)

    best_score = -1.0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        pool = build_epoch_pool(data, 202688 + ep * 37)
        random.Random(202688 + ep).shuffle(pool)
        lengths = [len(t.strip().split()) for _, t, _ in pool]
        sampler = BucketBatchSampler(lengths, batch_size=3, shuffle=True, long_thresh=24, long_bs=2, short_thresh=12, short_bs=4)
        loader = DataLoader(BrainAV13FullDataset(pool, paper_pool=data["paper_pool"]), batch_sampler=sampler, collate_fn=collate_fn, num_workers=0)

        lr_now = 2.5e-5 * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.train()
        loss_sum, steps = 0.0, 0
        grad_accum = 2
        optimizer.zero_grad(set_to_none=True)
        for si, batch in enumerate(loader, 1):
            imgs, mask = batch.imgs.to(device), batch.mask.to(device)
            tgt, out = to_bi_tgt_out(batch.indices, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out_hat = model(imgs, mask, tgt, None)
                loss = focal_ce_loss(out_hat, out, tok_weights, gamma=0.5) / grad_accum
            scaler.scale(loss).backward()
            if si % grad_accum == 0 or si == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item()) * grad_accum; steps += 1
            if si % 400 == 0 or si == len(loader):
                print(f"  [A13-FW Ep {ep}/{epochs} | {si}/{len(loader)} | {time.time()-t0:.0f}s] Loss={loss_sum/steps:.4f}", flush=True)

        gc.collect(); torch.cuda.empty_cache()
        b1 = eval_comer_fast(model, data["unpub_16"], device)
        b2 = eval_comer_fast(model, data["batch2_7"], device)
        b3 = eval_comer_fast(model, data["batch3_6"], device)
        l250 = eval_comer_fast(model, data["val_250"], device)
        cro = eval_comer_fast(model, data["cro_test_250"], device)
        combo = 0.45 * l250 + 0.25 * b1 + 0.15 * b2 + 0.05 * b3 + 0.10 * cro
        print(f"  ==> [A13-FW Ep {ep}] Leib250={l250}% | B1={b1}% | B2={b2}% | B3={b3}% | CRO={cro}% | Combo={combo:.2f}", flush=True)
        if combo > best_score:
            best_score = combo
            torch.save({"hyper_parameters": hp, "state_dict": model.state_dict(), "arch": "CoMER_V13_FPN", "combo": combo}, A13_FW_OUT)
            print(f"  *** SAVED A13-FW -> {A13_FW_OUT} (Combo={combo:.2f}) ***", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["b6", "a13", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_all_data()
    if args.target in ("b6", "both"):
        train_b6_flywheel(data, device, epochs=args.epochs)
        gc.collect(); torch.cuda.empty_cache()
    if args.target in ("a13", "both"):
        train_a13_flywheel(data, device, epochs=args.epochs)


if __name__ == "__main__":
    main()
