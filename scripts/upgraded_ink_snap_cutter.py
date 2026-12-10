"""
Upgraded Ink-Snap & Zero-Miss Two-Stage Cutter (绿框主切 + 橙框残余墨迹兜底)
Stage 1 (Primary - Green):
  - Multi-scale Tiled YOLOv8s (1024 + 1536, conf >= 0.22)
  - Height-guarded Single-Line Merge
  - Ink-Snap Stroke-Tail Protection + Margin/CCA Guard
Stage 2 (Rescue - Orange):
  - 2A: Low-confidence YOLO rescue (0.07 <= conf < 0.22) in uncovered areas
  - 2B: Residual Ink Line-Band Sweep on pixels outside Stage 1 + 2A masks
"""

from typing import Dict, List
import cv2
import numpy as np
import torch
import torchvision.ops as ops


def _is_valid_stroke_box(crop_gray: np.ndarray) -> bool:
    ch, cw = crop_gray.shape[:2]
    if ch < 16 or cw < 24:
        return False
    _, bin_inv = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_inv)
    if n_labels <= 1:
        return False
    total_pix = ch * cw
    has_valid_stroke = False
    for i in range(1, n_labels):
        comp_h = stats[i, cv2.CC_STAT_HEIGHT]
        comp_w = stats[i, cv2.CC_STAT_WIDTH]
        comp_area = stats[i, cv2.CC_STAT_AREA]
        if comp_h >= 0.85 * ch and comp_area >= 0.45 * total_pix:
            return False
        if 5 <= comp_h <= 0.92 * ch and 4 <= comp_w and comp_area >= 12:
            has_valid_stroke = True
    return has_valid_stroke


def merge_boxes_single_line(
    boxes: List[List[int]], max_gap_x: int, max_combined_w: int
) -> List[List[int]]:
    """Merge horizontally adjacent boxes on the same formula line without vertical chaining."""
    if not boxes:
        return []

    sorted_boxes = sorted(boxes, key=lambda b: (int((0.5 * (b[1] + b[3])) // 24), b[0]))
    merged: List[List[int]] = []

    for b in sorted_boxes:
        bx1, by1, bx2, by2 = b
        b_cy = 0.5 * (by1 + by2)
        b_h = max(1, by2 - by1)

        best_idx = -1
        best_gap = 10**9
        for idx in range(len(merged) - 1, -1, -1):
            cur = merged[idx]
            cur_cy = 0.5 * (cur[1] + cur[3])
            if abs(b_cy - cur_cy) > 120:
                continue
            cur_h = max(1, cur[3] - cur[1])
            y_overlap = min(cur[3], by2) - max(cur[1], by1)
            min_h = min(cur_h, b_h)

            same_line = (y_overlap > 0.35 * min_h) or (abs(b_cy - cur_cy) < 22)
            new_h = max(cur[3], by2) - min(cur[1], by1)
            if not same_line or new_h > max(cur_h, b_h) * 1.45:
                continue

            gap_x = max(0, max(bx1 - cur[2], cur[0] - bx2))
            new_w = max(cur[2], bx2) - min(cur[0], bx1)
            if gap_x <= max_gap_x and new_w <= max_combined_w and gap_x < best_gap:
                best_gap = gap_x
                best_idx = idx

        if best_idx >= 0:
            cur = merged[best_idx]
            cur[0] = min(cur[0], bx1)
            cur[1] = min(cur[1], by1)
            cur[2] = max(cur[2], bx2)
            cur[3] = max(cur[3], by2)
        else:
            merged.append([bx1, by1, bx2, by2])

    merged.sort(key=lambda b: (0.5 * (b[1] + b[3]), b[0]))
    return merged


def ink_snap_refine_box(
    gray: np.ndarray, box: List[int], pad_search_x: int = 24, pad_search_y: int = 18, final_pad: int = 18
) -> List[int]:
    """Keep safety padding and expand to catch connected stroke tails (integrals, subscripts)."""
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = box
    base_x1 = max(0, x1 - 12)
    base_y1 = max(0, y1 - 8)
    base_x2 = min(W, x2 + 12)
    base_y2 = min(H, y2 + 8)

    sx1 = max(0, x1 - pad_search_x)
    sy1 = max(0, y1 - pad_search_y)
    sx2 = min(W, x2 + pad_search_x)
    sy2 = min(H, y2 + pad_search_y)

    roi = gray[sy1:sy2, sx1:sx2]
    rh, rw = roi.shape[:2]
    if rh < 8 or rw < 8:
        return [base_x1, base_y1, base_x2, base_y2]

    blur = cv2.GaussianBlur(roi, (35, 35), 0)
    diff = cv2.subtract(blur, roi)
    _, ink = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n_labels <= 1:
        return [base_x1, base_y1, base_x2, base_y2]

    cx1 = max(0, x1 - sx1)
    cy1 = max(0, y1 - sy1)
    cx2 = min(rw, x2 - sx1)
    cy2 = min(rh, y2 - sy1)

    ux1, uy1, ux2, uy2 = base_x1, base_y1, base_x2, base_y2
    for i in range(1, n_labels):
        lx = int(stats[i, cv2.CC_STAT_LEFT])
        ly = int(stats[i, cv2.CC_STAT_TOP])
        lw = int(stats[i, cv2.CC_STAT_WIDTH])
        lh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 8 or lh > rh * 0.92:
            continue
        lx2, ly2 = lx + lw, ly + lh
        if lx2 > cx1 and lx < cx2 and ly2 > cy1 and ly < cy2:
            ux1 = min(ux1, max(0, sx1 + lx - final_pad))
            uy1 = min(uy1, max(0, sy1 + ly - final_pad))
            ux2 = max(ux2, min(W, sx1 + lx2 + final_pad))
            uy2 = max(uy2, min(H, sy1 + ly2 + final_pad))

    return [ux1, uy1, ux2, uy2]


def _box_coverage(inner: List[int], outer_list: List[List[int]]) -> float:
    """Fraction of `inner` box area covered by any box in `outer_list`."""
    ia = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    best = 0.0
    for o in outer_list:
        ix1 = max(inner[0], o[0])
        iy1 = max(inner[1], o[1])
        ix2 = min(inner[2], o[2])
        iy2 = min(inner[3], o[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        cov = inter / ia
        if cov > best:
            best = cov
    return best


def _residual_ink_rescue(
    gray: np.ndarray, covered_boxes: List[List[int]], max_boxes: int = 60
) -> List[List[int]]:
    """Sweep uncovered manuscript area for remaining horizontal & vertical ink strips using paper-mask guard."""
    H, W = gray.shape[:2]
    # Suppress footer/library stamp at bottom 5.5% on tall archive scans, and solid black scanner borders
    bot_guard = int(H * 0.945) if H > 2500 else H
    paper_mask = (gray > 28).astype(np.uint8) * 255

    blur = cv2.GaussianBlur(gray, (45, 45), 0)
    diff = cv2.subtract(blur, gray)
    _, ink = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
    ink = cv2.bitwise_and(ink, paper_mask)
    if bot_guard < H:
        ink[bot_guard:, :] = 0

    # Mask out already-covered boxes
    for x1, y1, x2, y2 in covered_boxes:
        ink[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 0

    # Group nearby horizontal strokes into candidate line strips
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (52, 7))
    dilated = cv2.dilate(ink, kernel, iterations=1)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated)

    candidates = []
    for i in range(1, n_labels):
        lx = int(stats[i, cv2.CC_STAT_LEFT])
        ly = int(stats[i, cv2.CC_STAT_TOP])
        lw = int(stats[i, cv2.CC_STAT_WIDTH])
        lh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if lw < 30 or lh < 18 or lh > 280 or lw > 2200 or area < 120:
            continue
        box = [max(0, lx - 10), max(0, ly - 10), min(W, lx + lw + 10), min(H, ly + lh + 10)]
        if _box_coverage(box, covered_boxes) < 0.45 and _is_valid_stroke_box(gray[box[1]:box[3], box[0]:box[2]]):
            candidates.append((area, box))

    # Also sweep vertical margin columns (90-deg rotated formulas: tall & narrow)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 64))
    v_dilated = cv2.dilate(ink, v_kernel, iterations=1)
    vn, _, vstats, _ = cv2.connectedComponentsWithStats(v_dilated)
    for i in range(1, vn):
        lx = int(vstats[i, cv2.CC_STAT_LEFT])
        ly = int(vstats[i, cv2.CC_STAT_TOP])
        lw = int(vstats[i, cv2.CC_STAT_WIDTH])
        lh = int(vstats[i, cv2.CC_STAT_HEIGHT])
        area = int(vstats[i, cv2.CC_STAT_AREA])
        if lw < 22 or lw > 280 or lh < 100 or lh > 1100 or lh < lw * 1.3 or area < 180:
            continue
        box = [max(0, lx - 10), max(0, ly - 10), min(W, lx + lw + 10), min(H, ly + lh + 10)]
        if _box_coverage(box, covered_boxes) < 0.45 and _is_valid_stroke_box(gray[box[1]:box[3], box[0]:box[2]]):
            candidates.append((area, box))

    candidates.sort(key=lambda x: -x[0])
    kept = [b for _, b in candidates[:max_boxes]]
    kept.sort(key=lambda b: (0.5 * (b[1] + b[3]), b[0]))
    return kept


def _run_vertical_margin_tta(
    yolo_model, img_bgr: np.ndarray, dev_str: str = "0", conf: float = 0.14
) -> List[List[int]]:
    """
    90-degree Rotated Margin TTA:
    Rotates the left 24% and right 24% margin strips 90 deg CW & CCW so upright-trained
    YOLOv8s directly detects 90-deg rotated vertical margin formulas, then maps boxes back.
    """
    H, W = img_bgr.shape[:2]
    if H < 1200 or W < 1000:
        return []

    margin_w = int(W * 0.24)
    strips = [
        (0, img_bgr[:, :margin_w]),
        (W - margin_w, img_bgr[:, W - margin_w:]),
    ]
    mapped_boxes: List[List[int]] = []

    for x_off, strip in strips:
        sh, sw = strip.shape[:2]
        # Try 90 deg CW (ROTATE_90_CLOCKWISE: new_w=sh, new_h=sw) and 90 deg CCW
        for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            rot = cv2.rotate(strip, rot_code)
            rh, rw = rot.shape[:2]
            raw = []
            ts = 1024
            stride = int(ts * 0.72)
            for rx in range(0, rw, stride):
                rx2 = min(rx + ts, rw)
                rx1 = max(0, rx2 - ts)
                tile = rot[:, rx1:rx2]
                res = yolo_model.predict(tile, imgsz=1024, conf=conf, verbose=False, device=dev_str)[0]
                for box in res.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    raw.append([rx1 + bx1, by1, rx1 + bx2, by2, float(box.conf[0])])
            if not raw:
                continue
            bt = torch.tensor([b[:4] for b in raw], dtype=torch.float32)
            st = torch.tensor([b[4] for b in raw], dtype=torch.float32)
            keep = ops.nms(bt, st, 0.38).tolist()
            filt = [[int(raw[i][0]), int(raw[i][1]), int(raw[i][2]), int(raw[i][3])] for i in keep]
            merged = merge_boxes_single_line(filt, max(90, int(rw * 0.04)), min(rw, 1600))
            for bx1, by1, bx2, by2 in merged:
                if (bx2 - bx1) < 60 or (by2 - by1) < 20:
                    continue
                if rot_code == cv2.ROTATE_90_CLOCKWISE:
                    # rot(x, y) came from orig(sx = y, sy = sh - 1 - x)
                    ox1 = max(0, x_off + by1 - 8)
                    ox2 = min(W, x_off + by2 + 8)
                    oy1 = max(0, sh - bx2 - 12)
                    oy2 = min(H, sh - bx1 + 12)
                else:
                    # ROTATE_90_COUNTERCLOCKWISE: rot(x, y) came from orig(sx = sw - 1 - y, sy = x)
                    ox1 = max(0, x_off + (sw - by2) - 8)
                    ox2 = min(W, x_off + (sw - by1) + 8)
                    oy1 = max(0, bx1 - 12)
                    oy2 = min(H, bx2 + 12)
                if ox2 > ox1 + 20 and oy2 > oy1 + 40:
                    mapped_boxes.append([ox1, oy1, ox2, oy2])

    return mapped_boxes


def add_dual_track_strips(boxes: List[List[int]], W: int, H: int) -> List[List[int]]:
    """
    Dual-Track Wide & Vertical Strip Fallback:
    Keep all clean boxes, AND emit merged wide strips for horizontally adjacent fragments
    plus merged tall strips for vertically adjacent narrow margin fragments.
    """
    if not boxes:
        return []
    max_gap_x = max(160, int(W * 0.08))
    max_w = min(int(W * 0.94), 2500)
    max_gap_y = max(120, int(H * 0.06))
    max_h = min(int(H * 0.60), 1200)

    extra = []
    n = len(boxes)
    for i in range(n):
        a = boxes[i]
        acy = 0.5 * (a[1] + a[3])
        acx = 0.5 * (a[0] + a[2])
        aw, ah = max(1, a[2] - a[0]), max(1, a[3] - a[1])
        for j in range(i + 1, n):
            b = boxes[j]
            bcy = 0.5 * (b[1] + b[3])
            bcx = 0.5 * (b[0] + b[2])
            bw, bh = max(1, b[2] - b[0]), max(1, b[3] - b[1])
            # Horizontal wide-strip pair
            if abs(bcy - acy) <= 90:
                y_ov = min(a[3], b[3]) - max(a[1], b[1])
                if y_ov > 0.25 * min(ah, bh) or abs(bcy - acy) < 30:
                    gap_x = max(0, max(b[0] - a[2], a[0] - b[2]))
                    new_w = max(a[2], b[2]) - min(a[0], b[0])
                    if gap_x <= max_gap_x and new_w <= max_w:
                        extra.append([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
            # Vertical margin column pair (both narrow)
            if aw <= 260 and bw <= 260 and abs(bcx - acx) <= 75:
                x_ov = min(a[2], b[2]) - max(a[0], b[0])
                if x_ov > 0.25 * min(aw, bw) or abs(bcx - acx) < 30:
                    gap_y = max(0, max(b[1] - a[3], a[1] - b[3]))
                    new_h = max(a[3], b[3]) - min(a[1], b[1])
                    if gap_y <= max_gap_y and new_h <= max_h:
                        extra.append([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
            # Stacked multi-line block pair (giant matrices / stacked equation systems up to 820px tall)
            if aw >= 380 and bw >= 380:
                x_ov = min(a[2], b[2]) - max(a[0], b[0])
                if x_ov > 0.45 * min(aw, bw):
                    gap_y = max(0, max(b[1] - a[3], a[1] - b[3]))
                    new_h = max(a[3], b[3]) - min(a[1], b[1])
                    if gap_y <= 80 and new_h <= 820:
                        extra.append([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])

    # Multi-line stacked cluster (3-5 stacked wide rows forming a giant matrix/system <= 820px tall)
    wide_rows = sorted([b for b in boxes if (b[2] - b[0]) >= 350], key=lambda b: b[1])
    if len(wide_rows) >= 3:
        cur = list(wide_rows[0])
        cnt = 1
        for r in wide_rows[1:]:
            x_ov = min(cur[2], r[2]) - max(cur[0], r[0])
            min_w = max(1, min(cur[2] - cur[0], r[2] - r[0]))
            gap_y = max(0, r[1] - cur[3])
            new_h = max(cur[3], r[3]) - min(cur[1], r[1])
            if x_ov > 0.35 * min_w and gap_y <= 95 and new_h <= 820:
                cur = [min(cur[0], r[0]), min(cur[1], r[1]), max(cur[2], r[2]), max(cur[3], r[3])]
                cnt += 1
            else:
                if cnt >= 3:
                    extra.append(cur)
                cur = list(r)
                cnt = 1
        if cnt >= 3:
            extra.append(cur)
    return boxes + extra


def run_zero_miss_cutter(
    yolo_model, img_bgr: np.ndarray, dev_str: str = "0", primary_conf: float = 0.22, low_conf: float = 0.07
) -> Dict[str, List[List[int]]]:
    """
    Two-stage Zero-Miss Cutter:
    - Single YOLO pass at low_conf=0.07 splits into primary (>= 0.22) and low-conf rescue (0.07..0.22)
    - Stage 2B adds residual ink strip fallback on uncovered pixels
    """
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    scales = [1024] if (W <= 1600 and H <= 1600) else [1024, 1536]

    primary_raw = []
    lowconf_raw = []

    use_half = (dev_str != "cpu") and torch.cuda.is_available()
    for ts in scales:
        stride = int(ts * 0.72)
        tiles = []
        coords = []
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                x2 = min(x + ts, W)
                y2 = min(y + ts, H)
                x1 = max(0, x2 - ts)
                y1 = max(0, y2 - ts)
                tiles.append(img_bgr[y1:y2, x1:x2])
                coords.append((x1, y1))

        # Batched FP16 GPU inference (batch=4) -> saturates 4GB GTX 1050 Ti cleanly without VRAM spill!
        for bi in range(0, len(tiles), 4):
            batch_tiles = tiles[bi:bi + 4]
            batch_coords = coords[bi:bi + 4]
            results = yolo_model.predict(batch_tiles, imgsz=1024, conf=low_conf, half=use_half, verbose=False, device=dev_str)
            for res, (x1, y1) in zip(results, batch_coords):
                for box in res.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    c = float(box.conf[0])
                    entry = [x1 + bx1, y1 + by1, x1 + bx2, y1 + by2, c]
                    if c >= primary_conf:
                        primary_raw.append(entry)
                    else:
                        lowconf_raw.append(entry)

    adaptive_gap = max(85, int(W * 0.035))
    adaptive_combined_w = min(int(W * 0.88), 2300)
    margin_x = max(6, int(W * 0.005))
    margin_y = max(6, int(H * 0.005))

    def _finalize(raw_list, min_w=30, min_h=18):
        if not raw_list:
            return []
        bt = torch.tensor([b[:4] for b in raw_list], dtype=torch.float32)
        st = torch.tensor([b[4] for b in raw_list], dtype=torch.float32)
        keep = ops.nms(bt, st, 0.38).tolist()
        filt = [[int(raw_list[i][0]), int(raw_list[i][1]), int(raw_list[i][2]), int(raw_list[i][3])] for i in keep]
        merged = merge_boxes_single_line(filt, adaptive_gap, adaptive_combined_w)
        out = []
        for b in merged:
            ref = ink_snap_refine_box(gray, b, pad_search_x=24, pad_search_y=18, final_pad=18)
            rx1, ry1, rx2, ry2 = ref
            rw, rh = rx2 - rx1, ry2 - ry1
            is_vertical_col = (rh > rw * 1.4 and rw <= 280 and rh <= 950)
            if rw < min_w or rh < min_h or (rh > 420 and not is_vertical_col) or rw > 2400:
                continue
            if (rx2 < margin_x * 2 or rx1 > W - margin_x * 2 or ry2 < margin_y * 2 or ry1 > H - margin_y * 2) and rw < 80:
                continue
            if _is_valid_stroke_box(gray[ry1:ry2, rx1:rx2]):
                out.append(ref)
        return out

    primary_boxes = _finalize(primary_raw, min_w=30, min_h=18)

    # Stage 2A: low-conf YOLO rescue boxes not already covered by primary
    low_boxes_all = _finalize(lowconf_raw, min_w=24, min_h=16)
    rescue_2a = [b for b in low_boxes_all if _box_coverage(b, primary_boxes) < 0.45]

    # Stage 2B: 90-degree rotated margin TTA for vertical margin formulas
    tta_vert = _run_vertical_margin_tta(yolo_model, img_bgr, dev_str=dev_str, conf=0.14)
    rescue_2b_tta = [b for b in tta_vert if _box_coverage(b, primary_boxes + rescue_2a) < 0.55]

    # Stage 2C: residual ink sweep on remaining uncovered areas
    covered_so_far = primary_boxes + rescue_2a + rescue_2b_tta
    rescue_2c = _residual_ink_rescue(gray, covered_so_far, max_boxes=60)

    rescue_boxes = rescue_2a + rescue_2b_tta + rescue_2c
    rescue_boxes.sort(key=lambda b: (0.5 * (b[1] + b[3]), b[0]))

    # Merge horizontally adjacent primary+rescue fragments, then add dual-track wide & vertical strips
    merged_all = merge_boxes_single_line(primary_boxes + rescue_boxes, adaptive_gap, adaptive_combined_w)
    all_boxes = add_dual_track_strips(merged_all, W, H)

    # Stage 3 (Adaptive Faint-Ink Unmasked Neighborhood Sweep):
    # 1. Detect ultra-faint ink via adaptive threshold + low diff (>8)
    # 2. Find any ink pixels STILL uncovered outside all_boxes
    # 3. For each uncovered cluster, grow a local unmasked neighborhood box so partially-clipped
    #    formulas (cov 0.1..0.69) and ultra-faint inline symbols reach >= 70% full coverage
    bot_guard = int(H * 0.945) if H > 2500 else H
    paper_mask = (gray > 28).astype(np.uint8) * 255
    blur = cv2.GaussianBlur(gray, (41, 41), 0)
    diff = cv2.subtract(blur, gray)
    _, faint1 = cv2.threshold(diff, 9, 255, cv2.THRESH_BINARY)
    faint2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7)
    full_ink = cv2.bitwise_and(cv2.bitwise_or(faint1, cv2.bitwise_and(faint2, (diff > 6).astype(np.uint8) * 255)), paper_mask)
    if bot_guard < H:
        full_ink[bot_guard:, :] = 0

    rem_ink = full_ink.copy()
    for x1, y1, x2, y2 in all_boxes:
        rem_ink[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (48, 16))
    dil3 = cv2.dilate(rem_ink, k3, iterations=1)
    n3, _, s3, _ = cv2.connectedComponentsWithStats(dil3)
    extra_patches = []
    for i in range(1, n3):
        lx, ly = int(s3[i, cv2.CC_STAT_LEFT]), int(s3[i, cv2.CC_STAT_TOP])
        lw, lh = int(s3[i, cv2.CC_STAT_WIDTH]), int(s3[i, cv2.CC_STAT_HEIGHT])
        area = int(s3[i, cv2.CC_STAT_AREA])
        if area < 60 or lw < 14 or lh < 12:
            continue
        if lh <= 320 and lw <= 2000:
            pb = [max(0, lx - 56), max(0, ly - 44), min(W, lx + lw + 56), min(H, ly + lh + 44)]
            extra_patches.append(pb)
        else:
            # Oversized uncovered ink block (e.g., dense prose/diagram): slice into overlapping horizontal strips
            strip_h = 200
            stride_y = 85
            for sy in range(ly, ly + lh, stride_y):
                sy1 = max(0, sy - 36)
                sy2 = min(H, sy + strip_h + 36)
                sx1 = max(0, lx - 48)
                sx2 = min(W, lx + lw + 48)
                if sx2 - sx1 > 2000:
                    mid = (sx1 + sx2) // 2
                    extra_patches.append([sx1, sy1, min(W, mid + 140), sy2])
                    extra_patches.append([max(0, mid - 140), sy1, sx2, sy2])
                else:
                    extra_patches.append([sx1, sy1, sx2, sy2])
    all_boxes = all_boxes + extra_patches

    return {"primary": primary_boxes, "rescue": rescue_boxes + extra_patches, "all": all_boxes}


def run_upgraded_cutter(
    yolo_model, img_bgr: np.ndarray, dev_str: str = "0", conf: float = 0.22, include_rescue: bool = True
) -> List[List[int]]:
    res = run_zero_miss_cutter(yolo_model, img_bgr, dev_str=dev_str, primary_conf=conf)
    return res["all"] if include_rescue else res["primary"]
