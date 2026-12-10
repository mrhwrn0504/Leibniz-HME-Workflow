"""
Train a lightweight CPU-only pre-filter to reject obvious PROSE_OR_NOISE crops
(Latin prose fragments, borders, blank/lines, diagrams) BEFORE GPU inference.
Trained strictly on finalized production volumes (no test-vol leakage).
"""
import os
import json
import pickle
import numpy as np
import cv2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

OUT_ROOT = r"D:\Leibniz_Math_Research\outputs"
MODEL_OUT = r"D:\Leibniz_Math_Research\ckpt\upgraded_v3\prose_noise_prefilter.pkl"


def extract_crop_features(img_path: str):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return None

    # Normalize ink polarity (dark ink on light paper)
    med = float(np.median(img))
    if med < 127:
        img = 255 - img
    # Adaptive threshold / Otsu
    _, bw = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(bw.mean())

    # Border ink fraction (3px rim)
    rim = 3
    border = np.zeros_like(bw, dtype=bool)
    border[:rim, :] = True; border[-rim:, :] = True
    border[:, :rim] = True; border[:, -rim:] = True
    border_ink = float(bw[border].mean())

    # Projections
    hp = bw.mean(axis=1)
    vp = bw.mean(axis=0)
    h_bands = float((hp > 0.05).mean())
    v_blank = float((vp < 0.02).mean())

    # Sobel gradients
    gx = np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)).mean()
    gy = np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)).mean()

    # Connected components
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8)
    if n_cc > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        valid = areas >= 4
        areas, widths, heights = areas[valid], widths[valid], heights[valid]
    else:
        areas = widths = heights = np.array([], dtype=np.float32)

    n_valid = float(len(areas))
    if n_valid > 0:
        med_h = float(np.median(heights)) / max(h, 1)
        med_w = float(np.median(widths)) / max(w, 1)
        max_a = float(areas.max()) / max(h * w, 1)
        flat_r = float((widths / np.maximum(heights, 1) > 4.0).mean())
        tall_r = float((heights / np.maximum(widths, 1) > 3.0).mean())
    else:
        med_h = med_w = max_a = flat_r = tall_r = 0.0

    # Intensity stats
    p10, p50, p90 = np.percentile(img, [10, 50, 90])

    return [
        float(h), float(w), float(np.log1p(h * w)), float(w / max(h, 1)),
        ink_ratio, border_ink,
        float(hp.mean()), float(hp.std()), float(hp.max()), h_bands,
        float(vp.mean()), float(vp.std()), v_blank,
        float(gx), float(gy), float(gx / max(gy, 1e-3)),
        n_valid, n_valid / max(w, 1), med_h, med_w, max_a, flat_r, tall_r,
        float(p10), float(p50), float(p90), float(p90 - p10),
    ]


def main():
    X, y, vols = [], [], []
    for d in sorted(os.listdir(OUT_ROOT)):
        if not d.startswith("production_scan_"):
            continue
        v = d.replace("production_scan_", "")
        fj = os.path.join(OUT_ROOT, d, f"vol_{v}_FINAL_LIBRARY.json")
        if not os.path.exists(fj):
            continue
        data = json.load(open(fj, encoding="utf-8"))
        for r in data["admitted_formulas"]:
            feat = extract_crop_features(r["path"])
            if feat is not None:
                X.append(feat); y.append(1); vols.append(v)
        for r in data["filtered_prose_or_noise"]:
            feat = extract_crop_features(r["path"])
            if feat is not None:
                X.append(feat); y.append(0); vols.append(v)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"Dataset loaded: total={len(y)} (Formula={int((y==1).sum())}, Prose/Noise={int((y==0).sum())})")

    clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=20, random_state=42
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]

    # Calibrate ultra-safe rejection threshold: Formula recall >= 99.0%
    best_th = 0.05
    for th in np.linspace(0.02, 0.50, 97):
        keep = probs >= th
        f_recall = float((keep & (y == 1)).sum()) / max(1, int((y == 1).sum()))
        n_reject = float((~keep & (y == 0)).sum()) / max(1, int((y == 0).sum()))
        if f_recall >= 0.990:
            best_th = float(th)
        if int(round(th * 100)) % 5 == 0:
            print(f"  th={th:.2f} -> FormulaRecall={f_recall*100:.2f}% | NoiseRejected={n_reject*100:.2f}%")

    keep = probs >= best_th
    f_rec = float((keep & (y == 1)).sum()) / int((y == 1).sum())
    n_rej = float((~keep & (y == 0)).sum()) / int((y == 0).sum())
    print(f"\nCALIBRATED SAFE THRESHOLD={best_th:.3f} -> FormulaRecall={f_rec*100:.2f}% | NoiseRejected={n_rej*100:.2f}%")

    clf.fit(X, y)
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    with open(MODEL_OUT, "wb") as f:
        pickle.dump({"model": clf, "threshold": best_th, "formula_recall": f_rec, "noise_rejected": n_rej}, f)
    print(f"Saved pre-filter -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
