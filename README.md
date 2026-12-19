# Deep Neuro-Fuzzy Classification of Psychological Stress Using Multimodal Sensor Data

**Author:** Parto Eshraghi Varnamkhasti  
**Course:** Fuzzy Control (Graduate Project) — Amirkabir University of Technology (AUT)  

---

## Overview
This repository implements a reproducible, leakage-free experimental pipeline for 3-class psychological stress classification (**Baseline**, **Stress**, **Amusement**) using multimodal physiological signals (**ECG** and **EDA**) from the **WESAD** dataset.

The project compares four model families under strict **Leave-One-Subject-Out (LOSO)** cross-validation:
1. **Traditional Machine Learning:** RBF-SVM and Random Forest
2. **Deep Learning:** Regularized PyTorch MLP
3. **Neuro-Fuzzy Systems:** First-Order Takagi-Sugeno-Kang Fuzzy Classifier with High-Dimensional Adaptive Membership Functions (**TSK-HDAMF**)
4. **Hybrid Deep Neuro-Fuzzy:** End-to-end Deep Feature Extractor + TSK-HDAMF Head (**Hybrid Deep-TSK**)

---

## Repository Structure
```text
├── configs/           # Experimental configuration files
├── data/
│   ├── raw/           # Raw WESAD .pkl files (excluded from Git via .gitignore)
│   └── processed/     # Extracted 60s feature dataset (wesad_features_60s.csv)
├── docs/              # Documentation and formal Persian report
├── paper/             # Reference papers and project report files
├── results/
│   ├── figures/       # 13 high-resolution (300 DPI) scientific plots
│   ├── metrics/       # Per-stage CSVs and master comparison table
│   └── models/        # Saved model artifacts (excluded if large)
├── scripts/           # Sequential Jupyter Notebooks (01 to 08)
├── src/               # Modular Python source code (preprocessing, features, evaluation, models)
├── tests/             # Sanity checks
├── .gitignore
└── requirements.txt