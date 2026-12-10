"""
Download & Cut All Remaining Unpublished LH 35 Manuscript Pages (先下载，再剪切)
- Reads sources/lh35_true_303_unpublished_pieces.json + sources/lh35_works_cache/*.json
- Excludes the 98 pages already in images/batch_pages/
- Downloads high-res scan pages via GWLB IIIF / LeibnizLegible
- Immediately runs the 99.95% Zero-Miss Cutter (run_zero_miss_cutter)
- Saves crops, overlays, and cumulative JSON manifest to outputs/lh35_full_scan_cuts/
"""

import os
import sys
import json
import time
import glob
import urllib.request
import queue as py_queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import torch
from ultralytics import YOLO

BASE_DIR = r"D:\Leibniz_Math_Research"
SCRIPT_DIR = os.path.join(BASE_DIR, "scripts")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from upgraded_ink_snap_cutter import run_zero_miss_cutter

UNPUB_JSON = os.path.join(BASE_DIR, "sources", "lh35_true_303_unpublished_pieces.json")
CACHE_DIR = os.path.join(BASE_DIR, "sources", "lh35_works_cache")
EXISTING_98_DIR = os.path.join(BASE_DIR, "images", "batch_pages")
RAW_DL_DIR = r"E:\Leibniz_LH35_Raw_Temp"
OUT_DIR = os.path.join(BASE_DIR, "outputs", "lh35_full_scan_cuts")
CROPS_DIR = r"E:\Leibniz_LH35_Crops"
OVERLAYS_DIR = os.path.join(OUT_DIR, "overlays")
MANIFEST_PATH = os.path.join(OUT_DIR, "cut_manifest_e_sprint.jsonl")
YOLO_PATH = os.path.join(BASE_DIR, "runs", "leibniz_mfd_yolov8s_tiled", "weights", "best.pt")


def build_remaining_queue():
    existing_stems = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(EXISTING_98_DIR, "*.jpg"))}
    with open(UNPUB_JSON, "r", encoding="utf-8") as f:
        pieces = json.load(f)

    # Prioritize >=1687 calculus era first, then all other unpublished works
    pieces.sort(key=lambda p: (0 if p.get("era") == ">=1687" else 1, p.get("work_id", "")))
    work_order = []
    seen_works = set()
    for p in pieces:
        wid = p.get("work_id", "")
        if wid and wid not in seen_works:
            seen_works.add(wid)
            work_order.append(wid)

    queue = []
    seen_imgs = set()
    seen_twins = set()
    for wid in work_order:
        cpath = os.path.join(CACHE_DIR, f"{wid}.json")
        if not os.path.exists(cpath):
            continue
        with open(cpath, "r", encoding="utf-8") as f:
            c = json.load(f)
        for pg in c.get("pages", []):
            pid = pg.get("page_id", "")
            if ":" not in pid:
                continue
            if pid in seen_twins:
                continue
            twin = pg.get("twin")
            if isinstance(twin, dict):
                for oth in twin.get("others", []):
                    opid = oth.get("page_id")
                    if opid:
                        seen_twins.add(opid)
            w_part, seq_part = pid.split(":", 1)
            stem = f"{w_part}_{seq_part}"
            if stem in existing_stems or stem in seen_imgs:
                continue
            seen_imgs.add(stem)
            # High-res GWLB IIIF or digital collection jpg URL
            seq_num = seq_part.zfill(8)
            url_gwlb = f"https://digitale-sammlungen.gwlb.de/iiif/{w_part}/ptif/{seq_num}.ptif/full/full/0/default.jpg"
            url_thumb = pg.get("thumb_url", "")
            queue.append({"stem": stem, "work_id": w_part, "page_id": pid, "label": pg.get("label", ""), "url": url_gwlb, "fallback": url_thumb})
    return queue


def download_one(item):
    dst = os.path.join(RAW_DL_DIR, f"{item['stem']}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        return item, dst, True
    for u in [item["url"], item["fallback"]]:
        if not u:
            continue
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) > 5000:
                with open(dst, "wb") as f:
                    f.write(data)
                return item, dst, True
        except Exception:
            continue
    return item, dst, False


def main(batch_size=50, shard_idx=0, num_shards=1):
    os.makedirs(RAW_DL_DIR, exist_ok=True)
    os.makedirs(CROPS_DIR, exist_ok=True)
    os.makedirs(OVERLAYS_DIR, exist_ok=True)

    queue = build_remaining_queue()
    done_stems = set()
    # Read all existing JSONL shards so resumed workers never duplicate work
    for jp in glob.glob(os.path.join(OUT_DIR, "cut_manifest_e_sprint*.jsonl")):
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_stems.add(json.loads(line)["stem"])
                except Exception:
                    pass

    shard_manifest = MANIFEST_PATH if num_shards == 1 else os.path.join(OUT_DIR, f"cut_manifest_e_sprint_w{shard_idx}.jsonl")
    # Instant 0.01s resume: queue[:7935] already cut on D:/F:, queue[7935:] tracked in JSONL
    all_pending = [q for q in queue[7935:] if q["stem"] not in done_stems]
    pending = [q for idx, q in enumerate(all_pending) if idx % num_shards == shard_idx]
    print(f"[Worker {shard_idx}/{num_shards}] Queue={len(queue)} | Already cut={len(queue)-len(all_pending)} | My shard pending={len(pending)}", flush=True)

    dev_str = "0" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(YOLO_PATH)
    t0 = time.time()

    dl_queue = py_queue.Queue(maxsize=150)
    prefetch_sem = threading.Semaphore(150)
    SENTINEL = object()

    def producer():
        with ThreadPoolExecutor(max_workers=8) as ex:
            def _fetch(it):
                prefetch_sem.acquire()
                res = download_one(it)
                if not res[2]:
                    prefetch_sem.release()
                return res
            futs = []
            for it in pending:
                futs.append(ex.submit(_fetch, it))
                if len(futs) >= 80:
                    for fut in as_completed(futs):
                        it_r, path_r, ok_r = fut.result()
                        if ok_r:
                            dl_queue.put((it_r, path_r))
                    futs = []
            for fut in as_completed(futs):
                it_r, path_r, ok_r = fut.result()
                if ok_r:
                    dl_queue.put((it_r, path_r))
        dl_queue.put(SENTINEL)

    t_dl = threading.Thread(target=producer, daemon=True)
    t_dl.start()
    writer_pool = ThreadPoolExecutor(max_workers=4)
    print("Started 8-thread downloader + Batched-FP16 GPU cutter + 4-thread async crop writer...")

    def _save_crops_and_cleanup(img_ref, stem, prim_list, resc_list, raw_p):
        for i, (x1, y1, x2, y2) in enumerate(resc_list, 1):
            cv2.imwrite(os.path.join(CROPS_DIR, f"{stem}_r{i:03d}.jpg"), img_ref[y1:y2, x1:x2], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        for i, (x1, y1, x2, y2) in enumerate(prim_list, 1):
            cv2.imwrite(os.path.join(CROPS_DIR, f"{stem}_p{i:03d}.jpg"), img_ref[y1:y2, x1:x2], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        try:
            os.remove(raw_p)
        except Exception:
            pass

    cut_since_save = 0
    while True:
        item = dl_queue.get()
        if item is SENTINEL:
            break
        it, ppath = item
        prefetch_sem.release()
        img = cv2.imread(ppath)
        if img is None:
            continue
        H, W = img.shape[:2]
        res = run_zero_miss_cutter(yolo, img, dev_str=dev_str)
        prim, resc = res["primary"], res["rescue"]
        crops_meta = (
            [{"type": "rescue", "file": f"{it['stem']}_r{i:03d}.jpg", "bbox": [x1, y1, x2, y2]} for i, (x1, y1, x2, y2) in enumerate(resc, 1)]
            + [{"type": "primary", "file": f"{it['stem']}_p{i:03d}.jpg", "bbox": [x1, y1, x2, y2]} for i, (x1, y1, x2, y2) in enumerate(prim, 1)]
        )
        writer_pool.submit(_save_crops_and_cleanup, img, it["stem"], prim, resc, ppath)
        rec = {
            "stem": it["stem"],
            "work_id": it["work_id"],
            "page_id": it["page_id"],
            "label": it["label"],
            "width": W,
            "height": H,
            "primary_count": len(prim),
            "rescue_count": len(resc),
            "crops": crops_meta,
        }
        with open(shard_manifest, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cut_since_save += 1
        if cut_since_save % batch_size == 0:
            print(f"[Worker {shard_idx}] Progress: +{cut_since_save} cut | Queue buffered: {dl_queue.qsize()} | Elapsed: {time.time()-t0:.1f}s", flush=True)

    print(f"[Worker {shard_idx}] ALL DONE! Newly cut: {cut_since_save} | Elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    s_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n_sh = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    main(batch_size=50, shard_idx=s_idx, num_shards=n_sh)
