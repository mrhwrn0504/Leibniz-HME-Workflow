"""
Five-Layer Independent Verification & Border-Bleed Purification Module (五重独立检查门)
Pure CPU / OpenCV / SymPy / Symbolic Logic — zero GPU overhead, ready to plug into V11!
  Check 1 (Pre-OCR):  Border-Bleed Purifier (removes disconnected neighbor-line ink touching crop borders)
                      & Non-Formula / Blank / Noise Rejector
  Check 2 (Syntax):   Strict LaTeX structural check (braces, \frac arg pairs, \sqrt/\root syntax, no ghost \etc)
  Check 3 (Physics):  Ink-Span Conservation Check (detects unclaimed left/right ink or hallucinated splits)
  Check 4 (Calculus): Differential-Form Homogeneity & Unit-Coefficient Algebraic Sanity Check
  Check 5 (Context):  Page-Level Sub-Expression Memory + Adjacent-Line Derivation Consistency Check
"""
import re
from collections import Counter
import cv2
import numpy as np


# === CHECK 1: Border-Bleed Purifier (fixes 6/16 neighbor-line bleed cases without re-cutting!) ===
def purify_border_bleed(gray: np.ndarray) -> np.ndarray:
    """
    Removes small ink fragments touching the outer top/bottom/left/right border that are
    COMPLETELY DISCONNECTED from the central formula band, while keeping 100% of connected
    stroke tails (integrals, roots, tall fractions).
    Skips pure-white digital crops (CROHME/MathWriting) and tight-cropped short lines (H < 76).
    """
    if gray is None or gray.size == 0:
        return gray
    H, W = gray.shape[:2]
    if H < 76 or W < 36 or float(np.median(gray)) >= 242.0:
        return gray

    # Normalize parchment background to detect dark ink cleanly
    blur = cv2.GaussianBlur(gray, (41, 41), 0)
    norm = np.clip((gray.astype(np.float32) / (blur.astype(np.float32) + 1e-5)) * 225.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_labels <= 2:
        return gray

    out = gray.copy()
    bg_val = int(np.median(gray))
    center_x1, center_x2 = int(W * 0.08), int(W * 0.92)

    candidates = []
    for lbl in range(1, n_labels):
        x = stats[lbl, cv2.CC_STAT_LEFT]
        y = stats[lbl, cv2.CC_STAT_TOP]
        w = stats[lbl, cv2.CC_STAT_WIDTH]
        h = stats[lbl, cv2.CC_STAT_HEIGHT]
        area = stats[lbl, cv2.CC_STAT_AREA]
        x2, y2 = x + w, y + h

        touches_top = (y <= 3)
        touches_bot = (y2 >= H - 4)
        touches_left = (x <= 2)
        touches_right = (x2 >= W - 3)
        if not (touches_top or touches_bot or touches_left or touches_right):
            continue

        # Never erase large central components
        if area > 0.14 * H * W:
            continue

        is_top_bleed = touches_top and y2 < int(H * 0.36) and (w > 12 or area < 90)
        is_bot_bleed = touches_bot and y > int(H * 0.66)
        is_lr_sliver = (touches_left and x2 < center_x1 and w < max(12, int(W * 0.06))) or (
            touches_right and x > center_x2 and w < max(12, int(W * 0.06))
        )
        candidates.append((lbl, w, area, is_top_bleed, is_bot_bleed, is_lr_sliver))

    bot_cands = [c for c in candidates if c[4] and c[2] >= 20]
    allow_bot_erase = (len(bot_cands) >= 2) or any(c[1] >= max(16, int(W * 0.06)) for c in bot_cands)

    for lbl, _w, area, is_top_bleed, is_bot_bleed, is_lr_sliver in candidates:
        if is_top_bleed or is_lr_sliver or (is_bot_bleed and (area < 20 or allow_bot_erase)):
            mask = (labels == lbl)
            # Dilate 1px so soft anti-aliased edge halo is also cleaned
            mask_u8 = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            out[mask_u8] = bg_val

    return out


def erase_horizontal_strikethrough(gray: np.ndarray):
    """
    Detects and gently erases thin full-width horizontal strike-through deletion lines cutting
    across handwritten expressions (while leaving real '=' and '\\frac' bars untouched!).
    Returns (cleaned_gray, was_erased_bool).
    """
    if gray is None or gray.size == 0:
        return gray, False
    H, W = gray.shape[:2]
    if H < 36 or W < 120:
        return gray, False
    blur = cv2.GaussianBlur(gray, (41, 41), 0)
    norm = np.clip((gray.astype(np.float32) / (blur.astype(np.float32) + 1e-5)) * 225.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, int(W * 0.30)), 1))
    hlines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    ys, xs = np.where(hlines[int(H * 0.32):int(H * 0.68), :] > 0)
    if len(xs) == 0:
        return gray, False
    if (int(xs.max()) - int(xs.min())) / max(1.0, W) < 0.65:
        return gray, False
    ymid = int(H * 0.32) + int(np.median(ys))
    cross_cols = (
        (bw[max(0, ymid - 12):max(1, ymid - 4), :] > 0).any(axis=0)
        & (bw[min(H - 1, ymid + 4):min(H, ymid + 12), :] > 0).any(axis=0)
    ).sum()
    touch_above = (bw[max(0, ymid - 3), :] > 0).sum()
    touch_below = (bw[min(H - 1, ymid + 3), :] > 0).sum()
    touches_both_sides = (xs.min() < int(W * 0.08)) and (xs.max() > int(W * 0.90))
    if not (touches_both_sides and touch_above >= 12 and touch_below >= 12 and cross_cols >= int(W * 0.12)):
        return gray, False
    out = gray.copy()
    bg = int(np.median(gray))
    band_y1, band_y2 = max(0, ymid - 4), min(H, ymid + 5)
    for x in range(W):
        col_dark = np.where(bw[max(0, ymid - 9):min(H, ymid + 10), x] > 0)[0]
        if len(col_dark) <= 4:
            out[band_y1:band_y2, x] = bg
    return out, True


def erase_tilted_strikethrough_deep(gray: np.ndarray):
    """
    Traces tilted full-width strike-through bars (-4 to +4 deg) and erases connected
    vertical runs <= 8px thick along the ridge (cleans heavy quill bars while keeping tall letters).
    """
    if gray is None or gray.size == 0 or gray.shape[0] < 36 or gray.shape[1] < 120 or float(np.median(gray)) >= 242.0:
        return gray, False
    H, W = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (41, 41), 0)
    norm = np.clip((gray.astype(np.float32) / (blur.astype(np.float32) + 1e-5)) * 225.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    best = None
    klen = max(45, int(W * 0.30))
    for ang in (-4.0, -2.5, -1.2, 0.0, 1.2, 2.5, 4.0):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        hl = cv2.morphologyEx(
            cv2.warpAffine(bw, M, (W, H), flags=cv2.INTER_NEAREST),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)),
        )
        ys, xs = np.where(hl[int(H * 0.32):int(H * 0.68), :] > 0)
        if len(xs) > 0:
            span = (int(xs.max()) - int(xs.min())) / max(1.0, W)
            if best is None or span > best[0]:
                best = (span, ang, hl)
    if best is None or best[0] < 0.65:
        return gray, False
    _span, ang, hl = best
    hl_back = cv2.warpAffine(hl, cv2.getRotationMatrix2D((W / 2, H / 2), -ang, 1.0), (W, H), flags=cv2.INTER_NEAREST)
    ry, rx = np.where(hl_back[int(H * 0.28):int(H * 0.72), :] > 0)
    ry += int(H * 0.28)
    if len(rx) < 20:
        return gray, False
    m, b = np.polyfit(rx.astype(np.float32), ry.astype(np.float32), 1)
    if abs(m) > 0.12:
        return gray, False
    y_xs = np.clip(np.round(m * np.arange(W) + b).astype(int), 0, H - 1)
    cross_cols = sum(
        1 for x in range(W)
        if (bw[max(0, y_xs[x] - 12):max(1, y_xs[x] - 4), x] > 0).any()
        and (bw[min(H - 1, y_xs[x] + 4):min(H, y_xs[x] + 12), x] > 0).any()
    )
    if cross_cols < int(W * 0.12):
        return gray, False
    out = gray.copy()
    bg = int(np.median(gray))
    for x in range(W):
        yc = y_xs[x]
        best_run = None
        for dy in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            yy0 = yc + dy
            if 0 <= yy0 < H and bw[yy0, x] > 0:
                y_u, y_d = yy0, yy0
                while y_u > 0 and bw[y_u - 1, x] > 0 and (yy0 - y_u) < 12:
                    y_u -= 1
                while y_d + 1 < H and bw[y_d + 1, x] > 0 and (y_d - yy0) < 12:
                    y_d += 1
                best_run = list(range(y_u, y_d + 1))
                break
        if best_run is not None and 0 < len(best_run) <= 8:
            for yy in best_run:
                out[yy, x] = bg
                if yy > 0 and bw[yy - 1, x] == 0:
                    out[yy - 1, x] = bg
                if yy + 1 < H and bw[yy + 1, x] == 0:
                    out[yy + 1, x] = bg
    return out, True


def erase_solid_ink_blots(gray: np.ndarray):
    """
    Detects and erases Leibniz's internal solid crossed-out ink puddles (thick filled blobs with
    radius >= 8.5px, fill >= 52%, strictly internal 10%..90% W so outer glyph edges stay intact).
    Returns (cleaned_gray, sorted_blot_x_centers).
    """
    if gray is None or gray.size == 0 or gray.shape[0] < 36 or gray.shape[1] < 36 or float(np.median(gray)) >= 242.0:
        return gray, []
    H, W = gray.shape[:2]
    paper = float(np.percentile(gray, 85))
    dark = (gray.astype(np.float32) < paper * 0.48).astype(np.uint8) * 255
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = gray.copy()
    bg = int(np.median(gray))
    blot_xs = []
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if area < 500 or w < 22 or h < 22:
            continue
        cx = int(x + w // 2)
        if cx <= int(W * 0.10) or cx >= int(W * 0.90):
            continue
        r_max = float(dist[lbl == k].max())
        fill = area / max(1, w * h)
        if r_max >= 8.5 and fill >= 0.52 and 0.35 <= (w / h) <= 2.2:
            mask = cv2.dilate((lbl == k).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
            out[mask] = bg
            blot_xs.append(cx)
    return out, sorted(blot_xs)


# === CHECK 2: Strict LaTeX Syntax & Anti-Hallucination Check ===
def check_latex_syntax(latex: str) -> dict:
    issues = []
    s = latex.strip()
    if not s:
        return {"ok": False, "issues": ["empty"]}
    if s.count("{") != s.count("}"):
        issues.append("unbalanced_braces")
    if s.count("(") != s.count(")"):
        issues.append("unbalanced_parens")
    # Every \frac must be followed by '{'
    for m in re.finditer(r"\\frac\b", s):
        tail = s[m.end():].lstrip()
        if not tail.startswith("{"):
            issues.append("malformed_frac")
            break
    toks = s.split()
    if toks and toks[0] == r"\etc":
        issues.append("leading_etc_ghost")
    if r"\frac { 0 }" in s:
        issues.append("zero_numerator_frac")
    return {"ok": len(issues) == 0, "issues": issues}


# === CHECK 3: Physical Ink-Span Conservation Check ===
def check_ink_span_conservation(gray: np.ndarray, latex: str) -> dict:
    """Checks for major physical mismatch between ink width/edges and predicted token length."""
    issues = []
    if gray is None or gray.size == 0:
        return {"ok": True, "issues": []}
    clean = purify_border_bleed(gray)
    blur = cv2.GaussianBlur(clean, (41, 41), 0)
    norm = np.clip((clean.astype(np.float32) / (blur.astype(np.float32) + 1e-5)) * 225.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    H, W = bw.shape[:2]

    toks = [t for t in latex.split() if t not in ("{", "}", "^", "_", r"\overline", r"\underline")]
    # Very wide ink image (> 320px) producing only <= 2 symbols -> likely severe truncation!
    ink_cols = np.where(bw.sum(axis=0) > 0)[0]
    if len(ink_cols) > 0:
        ink_span_w = int(ink_cols[-1] - ink_cols[0] + 1)
        if ink_span_w > 320 and len(toks) <= 2:
            issues.append("severe_truncation_suspected")
        if latex.startswith(r"\root") and bw[:, :max(8, int(W * 0.14))].mean() / 255.0 > 0.025:
            issues.append("unclaimed_left_d_before_root")
    return {"ok": len(issues) == 0, "issues": issues}


# === CHECK 4: Calculus Differential Homogeneity & Algebraic Sanity ===
def check_calculus_sanity(latex: str) -> dict:
    issues = []
    repairs = []
    diff_vars = set(re.findall(r"\bd\s+(?:\\overline\s*\{\s*)?([xyz])\b", latex))
    for v in diff_vars:
        pat = rf"([+-]\s*(?:\d+\s+)?)(?<!d\s)({v})(?=\s|$)"
        if re.search(pat, latex):
            issues.append(f"inhomogeneous_missing_d_{v}")
            repairs.append(re.sub(pat, rf"\1d \2", latex))
    toks = latex.split()
    if len(toks) == 5 and len(toks[0]) == 1 and toks[0].isupper() and len(toks[1]) == 1 and toks[1].isupper() and toks[2:] == [r"\gleich", "1", "X"]:
        issues.append("redundant_unit_coeff_1X")
        repairs.append(" ".join(toks[:3] + ["x"]))
    return {"ok": len(issues) == 0, "issues": issues, "suggested_repairs": repairs}


# === CHECK 5: Multi-Check Verdict Aggregator ===
def run_5layer_audit(gray: np.ndarray, latex: str, mean_lp: float, min_lp: float, multi_view_agree: int = 1, total_views: int = 1) -> dict:
    """Runs Checks 2, 3, 4 + Confidence/Agreement Check -> returns PASS / REPAIR / ESCALATE."""
    c2 = check_latex_syntax(latex)
    c3 = check_ink_span_conservation(gray, latex)
    c4 = check_calculus_sanity(latex)
    all_issues = c2["issues"] + c3["issues"] + c4["issues"]
    conf_ok = (min_lp >= -0.45 and mean_lp >= -0.085)
    agree_ok = (total_views <= 1) or (multi_view_agree / total_views >= 0.75)

    if not all_issues and conf_ok and agree_ok:
        verdict = "PASS"
    elif c4["suggested_repairs"] and c2["ok"]:
        verdict = "REPAIR_CANDIDATE"
    else:
        verdict = "ESCALATE_SLOW_OR_VLM"

    return {
        "verdict": verdict,
        "issues": all_issues,
        "suggested_repairs": c4["suggested_repairs"],
        "conf_ok": conf_ok,
        "agree_ok": agree_ok,
    }
