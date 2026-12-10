# AGENTS.md — AI Agent Handoff Guide

This file is designed so any AI coding/research assistant can immediately understand, run, maintain, and extend `Leibniz-HME-Workflow`.

## 1. Mission & Core Principles
- **Goal**: Extract, recognize, and verify handwritten mathematical expressions from Leibniz LH 35 manuscripts into clean LaTeX + structured JSON/Markdown.
- **Editorial Rule**: Always preserve raw OCR transcriptions (`GREEN` / `YELLOW` / `RESCUED`). Any mathematical corrections (e.g., sign errors, missing `dy`, Latin abbreviation expansion) must be recorded as **suggestions**, never silently overwriting raw transcripts without image verification.

## 2. Clean Entry Points
| Task | Command | Notes |
| :--- | :--- | :--- |
| Full pipeline (cut + prefilter + extract + cleanup) | `python scripts/lh35_streamlined_pipeline.py --vols <VOL_IDS> --cut-first --cleanup-crops` | Recommended single entry point |
| Scan existing crops | `python scripts/scan_lh35_volume_production.py --vols <VOL_IDS> --skip-done` | Writes per-volume JSON, LaTeX, and Yellow contact sheets |
| Train/re-calibrate CPU pre-filter | `python scripts/train_prose_noise_prefilter.py` | CPU-only; safe to run alongside GPU jobs |
| Fine-tune main recognition model | `python scripts/train_flywheel_hard_fixes.py --target b6` | Uses curriculum + hard-fix samples |

## 3. Environment & Path Adaptation
- The pruned scripts currently reference default Windows paths (e.g., `D:\Leibniz_Math_Research`, `E:\Leibniz_LH35_Crops`).
- **First thing to do on a new machine**: Update `BASE_DIR`, `CROPS_DIR`, `OUT_ROOT`, and `PYTHON` in:
  - `scripts/lh35_streamlined_pipeline.py`
  - `scripts/download_and_cut_remaining_lh35.py`
  - `scripts/scan_lh35_volume_production.py`
  - `scripts/train_prose_noise_prefilter.py`
- Install Python dependencies from `repos/Leibniz-HME/requirements.txt` plus `opencv-python`, `scikit-learn`, `ultralytics`, `lightning`, `einops`, `torchmetrics`.

## 4. How to Take Over Post-Extraction Collation (For Text/Math LLMs)
When given exported Markdown/JSON formula records:
1. Group strictly by **volume archive ID** (e.g., `00068024`) and **page ID** (`00068024_0018`). Do not merge unheaded records into Volume 1.
2. Classify each record (e.g., core formula, series fragment, differential/integral relation, isolated variable/geometric label).
3. Check for:
   - Sign anomalies in known series (e.g., $\arctan y$ expansion)
   - Missing differential variables ($dy$, $dx$) or integration constants
   - 17th-century Latin abbreviations (`ad`, `et`, `ut`, `seu`, `vel`, `&c.`)
4. Keep raw LaTeX intact and put reconstructions in a `[Collation Suggestion]` block.
