<div align="center">

# 📜 Leibniz-HME-Workflow

**End-to-End Handwritten Mathematical Formula Extraction, Filtering & AI Collation for 17th-Century Leibniz Manuscripts (LH 35)**

*17 世纪莱布尼茨数学手稿（LH 35）全自动公式切片、杂音过滤、识别与 AI 校勘工作流*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CoMER-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Pipeline](https://img.shields.io/badge/Pipeline-4--Stage%20Streamlined-00B894)](#-architecture)
[![AI Handoff](https://img.shields.io/badge/AI%20Agent-Ready%20(AGENTS.md)-8A2BE2)](./AGENTS.md)
[![Manuscripts](https://img.shields.io/badge/LH%2035-55%20Volumes%20%7C%2026%2C120%20Formulas-F39C12)](#-highlights--verified-metrics)

[English](#-overview) · [中文简介](#-项目简介) · [📚 55-Volume Edition](./edition/00_全55卷校勘总目录与疑点汇总.md) · [Architecture](#-architecture) · [Quickstart](#-quickstart) · [AI Handoff](./AGENTS.md)

</div>

---

## 📚 Published 55-Volume Scholarly Edition

> **📖 [Browse the Complete 55-Volume Collated Edition (`edition/`)](./edition/00_全55卷校勘总目录与疑点汇总.md)**  
> **🧮 [Core Mathematical Theorems & Formal Verification Compendium (33 Verified Identities + 43 Derivation Links + 732 Theorems)](./edition/01_核心数学定理与形式化验证汇编.md)**  
> **🔬 [Official Akademie-Ausgabe Style Spot-Check & Paleographic Study](./edition/02_官方体例抽查翻译与疑点研究.md)**  
> **🔎 [Full 1,274-Page Visual Spot-Check Suspect Ledger (168 Findings)](./edition/04_全55卷逐页抽查疑点总账.md)**  
> **🧹 [Phase 2 Resolution & Latin Artifact Audit Report (115 Visual Audits + 1,086 Latin Notes)](./edition/05_第二阶段疑点清零与拉丁文清洗报告.md)**  
> **🏛️ [Phase 4 Official Akademie-Ausgabe Demonstration Edition (Vols. 8, 17, 31)](./edition/06_重点示范卷官方体例精校（第8_17_31卷）.md)**  
> All **55** LH 35 manuscript volumes (**26,120** records) have been organized into a publication-ready Markdown edition, separating **13,966 core mathematical formulas & derivations** from **12,154 isolated characters & geometric point labels** (appendices), with non-destructive `[校勘建议]` notes, formal SymPy verification tags, and visual audit results.

## 🌟 Highlights & Verified Metrics

- **Full LH 35 Coverage**: Processed **55** manuscript volumes (**53,490** candidate crops) into **26,120** structured LaTeX formula records.
- **High-Recall CPU Pre-Filter**: Rejects **50.21%** of prose, ink smudges, and border noise *before* GPU inference while preserving **99.04%** of true mathematical formulas.
- **Automated Verification**: **25,893 / 26,120 (99.13%)** extracted formulas pass structural and symbolic health checks automatically; edge cases are routed to visual contact sheets (`YELLOW`) for rapid review.
- **Zero-Bloat Codebase**: Pruned from 120+ experimental scripts down to a clean **27-script** core pipeline + CoMER backbone.
- **AI-Agent Native**: Ships with [`AGENTS.md`](./AGENTS.md) so Claude, Gemini, GPT, or Cursor can immediately take over scanning, model training, or scholarly collation.

---

## 📖 Overview

Historical mathematical manuscripts—such as Gottfried Wilhelm Leibniz's **LH 35** archive—combine dense 17th-century Latin cursive, marginalia, geometric diagrams, and non-standard calculus notation. Standard OCR pipelines either miss faint differentials or drown in prose false positives.

**Leibniz-HME-Workflow** solves this with a streamlined four-stage pipeline:
1. **Zero-Miss Formula Cutter** captures every candidate mathematical region from high-resolution manuscript scans.
2. **CPU Pre-Filter** strips out obvious Latin prose and page artifacts in milliseconds without touching GPU VRAM.
3. **Multi-Brain Recognition & Symbolic Gate** converts crops to LaTeX and enforces mathematical grammar consistency.
4. **AI Post-OCR Collation** groups formulas by archive volume and page, flagging sign anomalies, missing differentials, and Latin abbreviations as non-destructive editorial suggestions.

## 📖 项目简介

**Leibniz-HME-Workflow** 是一套专为 **17 世纪莱布尼茨数学手稿（LH 35）** 打造的端到端公式提取与校勘工作流，针对历史手稿中拉丁文手写体与微积分符号混排、墨迹干扰多等痛点做了深度优化：
- **从 120+ 实验脚本精简为 27 个核心模块**，去掉全部冗余依赖，开箱即用；
- **前置过滤模型**仅用 CPU 即可拦截 **50.21%** 的正文与杂音切片，同时保证 **99.04%** 的真公式不漏掉；
- **保留原始转录优先**，支持将导出结果直接交给各类 AI 大模型进行数学上下文校勘。

---

## 🏗 Architecture

```mermaid
flowchart LR
    A["📄 Manuscript Scans<br/>(LH 35 Pages)"] --> B["✂️ Stage 1: Zero-Miss Cutter<br/>upgraded_ink_snap_cutter.py"]
    B --> C["🧹 Stage 2: CPU Pre-Filter<br/>99.04% Recall · 50.21% Noise Rejected"]
    C --> D["🧠 Stage 3: Recognition & Gate<br/>CoMER + LinearScan + Symbolic Check"]
    D -->|High Confidence| E["🟢 GREEN Library<br/>JSON · Markdown · HTML"]
    D -->|Flagged| F["🟡 YELLOW Contact Sheets<br/>Visual Review"]
    E --> G["🤖 Stage 4: AI Collation<br/>Context & Sign Verification"]
```

---

## 🚀 Quickstart

### 1. Run the Full Streamlined Pipeline
Cut candidate formulas from raw pages, filter noise, run recognition, and clean up temporary crops in one command:
```bash
python scripts/lh35_streamlined_pipeline.py --vols 00068024 00068036 --cut-first --cleanup-crops
```

### 2. Scan Existing Formula Crops Only
```bash
python scripts/lh35_streamlined_pipeline.py --vols 00068024
```

### 3. Train / Calibrate Models
```bash
# Lightweight CPU pre-filter (safe to run alongside GPU jobs)
python scripts/train_prose_noise_prefilter.py

# Curriculum + hard-example fine-tuning for the main recognition model
python scripts/train_flywheel_hard_fixes.py --target b6
```

---

## 📂 Repository Structure

```text
Leibniz-HME-Workflow/
├── AGENTS.md                            # Dedicated AI agent handoff & operation manual
├── README.md                            # Project overview & quickstart
├── .gitignore                           # Excludes checkpoints, raw images, and outputs
├── scripts/
│   ├── lh35_streamlined_pipeline.py     # Single-entry CLI (Cut -> Prefilter -> Extract -> Cleanup)
│   ├── download_and_cut_remaining_lh35.py
│   ├── scan_lh35_volume_production.py   # Production scanner + Green/Yellow gating
│   ├── train_prose_noise_prefilter.py   # CPU pre-filter trainer & threshold calibrator
│   ├── train_flywheel_hard_fixes.py     # Hard-example curriculum trainer
│   └── ... (22 core helper & eval modules)
└── repos/
    └── Leibniz-HME/                     # Clean CoMER backbone, vocabulary & LaTeX normalizer
```

---

## 🤖 For AI Agents Taking Over

> **New AI assistant joining this project?**  
> Start by reading **[`AGENTS.md`](./AGENTS.md)**. It documents the exact entry commands, path adaptation checklist for new environments, and the non-destructive collation rules for auditing Leibniz manuscript transcriptions.

---

## 📦 Checkpoints & Data Notice

Large binary model weights (`*.pt`, `*.pkl`), raw manuscript page scans, and intermediate crop directories are excluded from Git via `.gitignore`. Place your trained checkpoints under `ckpt/upgraded_v3/` before running production inference.
