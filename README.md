# Leibniz-HME-Workflow

A streamlined, end-to-end workflow for extracting, filtering, recognizing, and verifying handwritten mathematical formulas from historical Leibniz manuscripts (LH 35).

> **For AI Agents**: Read [`AGENTS.md`](./AGENTS.md) first for architecture, entry points, model roles, and exact CLI usage.

## Architecture Overview

The workflow is organized into four clean stages:

1. **Zero-Miss Formula Cutter** (`scripts/download_and_cut_remaining_lh35.py` + `scripts/upgraded_ink_snap_cutter.py`)
   - Downloads manuscript page scans and crops candidate formula regions with high recall.
2. **CPU Pre-Filter** (`scripts/train_prose_noise_prefilter.py` -> `prose_noise_prefilter.pkl`)
   - Lightweight CPU-only `HistGradientBoostingClassifier` that rejects obvious prose/border/noise crops before GPU inference (calibrated at **99.04% formula recall**, **50.21% noise rejection**).
3. **Multi-Brain Formula Recognition & Verification** (`scripts/scan_lh35_volume_production.py`)
   - Runs CoMER-based / linear-scan recognition models with grammar/symbolic checks and separates outputs into:
     - `GREEN`: high-confidence formulas
     - `YELLOW`: flagged for visual contact-sheet or LLM review
4. **LLM / AI Post-OCR Mathematical Collation**
   - Uses exported Markdown/JSON files for contextual mathematical verification (sign checks, missing differentials, Latin abbreviations, cross-page derivation linking) without altering raw transcriptions.

## Quickstart

### Single-Command Streamlined Pipeline
```bash
python scripts/lh35_streamlined_pipeline.py --vols 00068024 00068036 --cut-first --cleanup-crops
```

### Scan Already-Cropped Volumes Only
```bash
python scripts/lh35_streamlined_pipeline.py --vols 00068024
```

### Training & Calibration
- **Train CPU Pre-filter**: `python scripts/train_prose_noise_prefilter.py`
- **Flywheel Hard-Example Fine-tuning**: `python scripts/train_flywheel_hard_fixes.py --target b6`

## Repository Structure
- `scripts/lh35_streamlined_pipeline.py`: Single-entry CLI orchestrator (`Cut -> Prefilter -> Extract -> Cleanup`).
- `scripts/`: Minimal 27-file production & training dependency set (pruned from 120 experimental scripts).
- `repos/Leibniz-HME/`: Clean CoMER backbone model, vocabulary, and LaTeX normalization utilities.
- `AGENTS.md`: Dedicated AI agent handoff and operation guide.

## Notes on Checkpoints & Data
Model weights (`*.pt`, `*.pkl`), raw manuscript pages, and crop datasets are excluded via `.gitignore`. Place trained checkpoints in `ckpt/upgraded_v3/` before running production scans.
