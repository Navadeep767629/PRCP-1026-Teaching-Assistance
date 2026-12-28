# PRCP-1026 — Teaching Assistant Evaluation (TAE)

An end-to-end, leak-free statistical analysis, duplicate-leakage audit, ordinal classification benchmark, and algorithmic fairness study on the **University of Wisconsin–Madison Teaching Assistant Evaluation (TAE)** dataset (`tae.csv`).

> **Problem Clarification:** While Task 2's prompt mentions *"predicting the performance of the students"*, the dataset specification defines the target (`Class_attribute`) as **teaching assistant (TA) evaluation scores** divided into 3 balanced ordinal categories: **`1 = Low`**, **`2 = Medium`**, and **`3 = High`**.

---

## Key Headline Results

| Metric | Value | Benchmark / Context |
|---|---|---|
| **Dataset Scale** | **151 raw** (`110` unique complete rows) · 6 cols · 0 nulls | **41 exact duplicates (27.2%)** + **4 conflicting-label groups (12 rows)** |
| **Bayes Accuracy Ceiling (Raw)** | **96.69%** (`146 / 151`) | Irreducible label noise floor |
| **Leakage Inflation Caught** | **+23.6 to +28.7 pp** fake accuracy on naive random CV | `Decision Tree`: **61.1% → 32.4%**, `KNN k=1`: **61.3% → 33.2%** |
| **Champion Model (`LogReg Core-3`)** | **Acc = 0.4773** · **Macro-F1 = 0.4674** · **QWK = 0.3275** | vs. Dummy Acc **0.3455**, Macro-F1 **0.1710**, QWK **0.0000** |
| **Ordinal Safety (Within-1 Tier)** | **86.2% (5×6 CV)** · **86.4% (95/110 LOOCV)** | Only **15** severe `Low ↔ High` flips (`13.6%`) |
| **Calibration & Ranking** | **Log-Loss = 1.0654** · **ROC-AUC = 0.6172** | `6.16 ms` single-record latency |
| **Fairness Audit Finding** | **+90.6 pp** Demographic Parity Gap on `P(High)` | Human-in-the-loop coaching aid only — **never punitive!** |

---

## Project Structure

```text
Teaching Assistance/
├── PRCP_1026_Teaching_Assistance_Advanced_Analysis.ipynb   # Single complete executed notebook (38 cells, 2.93 MB)
├── tae.csv                                                 # Original 151-row UW-Madison TAE dataset
├── tae_production_model.joblib                             # Serialized champion pipeline bundle (3.46 KB)
├── README.md                                               # This documentation
└── outputs/
    ├── figures/                                            # 12 standalone high-DPI PNG charts (150 DPI)
    │   ├── 01_data_quality_integrity_dashboard.png         # Row integrity map, balance & ID sparsity
    │   ├── 02_univariate_distributions.png                 # Binary skew, Class_size histogram & Q–Q plot
    │   ├── 03_spurious_significance_illusion.png           # Raw vs. deduplicated p-values & Cramér's V
    │   ├── 04_bivariate_performance_patterns.png           # Stacked bars, violin/strip & KDE overlays
    │   ├── 05_multivariate_confounding_forest_plot.png     # Native×Semester interaction & odds-ratio forest plot
    │   ├── 06_duplicate_leakage_illusion.png               # Dumbbell plot exposing +24–29 pp leak inflation
    │   ├── 07_feature_representation_ablation.png          # Core-2/3 vs. OHE vs. TargetEncoder heatmaps
    │   ├── 08_model_comparison_leaderboard.png             # 17-model QWK, Accuracy & zoomed Pareto frontier
    │   ├── 09_confusion_matrices_loocv.png                 # Out-of-fold confusion matrices (LOOCV)
    │   ├── 10_champion_diagnostics_roc_pr_cal_lc.png       # OvR ROC, PR, calibration & learning curve
    │   ├── 11_interpretability_probability_surfaces.png    # Coefficients, permutation importance & 2D surfaces
    │   └── 12_fairness_audit_comparison.png                # Demographic parity gaps & Core-3 vs. Fair-2 tradeoff
    ├── tables/                                             # 27 exported CSV tables (exact match with notebook)
    │   ├── 01_environment_info.csv ... 07_iqr_outliers.csv
    │   ├── 08_hypothesis_tests_raw_vs_dedup.csv
    │   ├── 10_interaction_native_x_semester.csv
    │   ├── 13_leakage_audit_results.csv
    │   ├── 14_feature_encoding_ablation.csv
    │   ├── 15_model_comparison_leaderboard.csv
    │   ├── 16_nested_cv_results.csv
    │   ├── 17_group_aware_sgkf_dedup.csv                   # 5-fold StratifiedGroupKFold (zero feature-vector overlap)
    │   ├── 18_loocv_verification.csv
    │   ├── 19_dedup_sensitivity_results.csv
    │   ├── 20_wilcoxon_significance_tests.csv
    │   ├── 21_bootstrap_95ci_champion.csv
    │   ├── 22_error_severity_breakdown.csv
    │   ├── 23_top10_high_confidence_errors.csv
    │   ├── 24_production_scorecard.csv
    │   ├── 25_algorithmic_fairness_audit.csv
    │   ├── 26_fairness_sensitivity_ablation.csv
    │   └── 27_production_smoke_test.csv
    ├── models/
    │   ├── tae_production_model.joblib                     # Copy of serialized production bundle
    │   └── model_metadata.json                             # Schema, metrics & ethical deployment note
    └── reports/
        └── PRCP_1026_Executive_Report.md                   # Standalone executive summary report
```

---

## Core Discoveries & Modeling Summary

### 1. Forensic Data Quality & Spurious Significance
- **Block duplication anomaly:** Rows `1–39` vs. `40–78` are **38/39 identical** (only Row 9/48 flips `Semester` from Summer `1` to Regular `2`).
- **Spurious significance vanishes after deduplication:** `Instructor` (`p: 0.017 → 0.571`, bias-corrected Cramér's V **`0.000`**) and `Course` (`p: 0.009 → 0.257`) collapse into noise once exact duplicates are removed, while `Native_teacher` (`p = 0.0083`) and `Semester` (`p = 0.0112`) stay significant.
- **Confounding & ceiling interaction:** Native English TAs are disproportionately assigned to Summer terms (`31.0%` vs `11.5%`, `p = 0.0189`), and **the gap disappears in Summer** (Non-Native Summer mean **`2.63/3`** vs. Native Summer **`2.57/3`**). Only the **Non-Native + Regular** segment (`n = 77`) averages below `2.0` (`1.82/3`).

### 2. Model Comparison Highlights (Leak-Free 5×6 CV, `N = 110`)

| Model | Accuracy | Macro-F1 | QWK | Within-1 | Log-Loss | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **02. LogReg (`Core-3`) — Champion** | **0.4773** | **0.4674** | 0.3275 | 0.8621 | 1.0654 | 0.6172 |
| 03. Ordinal LogReg (`Core-3`) | 0.4742 | 0.4654 | 0.3237 | 0.8682 | **1.0626** | **0.6173** |
| 05. LDA (`Core-3`) | 0.4742 | 0.4656 | **0.3283** | **0.8697** | 1.0758 | 0.6154 |
| 16. Soft Voting (`LR+Ord+LDA`) | 0.4758 | 0.4665 | 0.3207 | 0.8652 | 1.0649 | 0.6169 |
| 14. LogReg (`TE-Full`, w/ IDs) | 0.4439 | 0.4307 | 0.2645 | 0.8485 | 1.0902 | 0.5924 |
| 10. Random Forest (`d=3, Core-3`) | 0.4076 | 0.3947 | 0.2571 | 0.8561 | 1.1007 | 0.5529 |
| 01. Dummy (Most Frequent) | 0.3455 | 0.1710 | 0.0000 | 0.6727 | 23.5922 | 0.5000 |

- **Zero-overlap group-aware validation (`StratifiedGroupKFold` 5-fold & `GroupShuffleSplit` 80/20 on exact 5-feature tuple):** Guarantees even the 4 conflicting-label feature vectors inside `N=110` never cross splits. `Ordinal LogReg (Core-3)` / `LDA (Core-3)` / `Soft Voting` achieve **GroupCV Acc = `0.4727`, QWK = `0.3229`** (`Ordinal LogReg` best Log-Loss **`1.0568`**); dynamic Nested-CV winner **`LogReg (Core-3, C=0.25)`** achieves **`Acc = 0.435, Macro-F1 = 0.436, QWK = 0.468, Log-Loss = 1.035`** on the zero-overlap hold-out (`23` rows).
- Statistically beats Dummy, Gradient Boosting, Random Forest, and full OHE LogReg under **Holm-adjusted Wilcoxon signed-rank tests (`p < 0.05`)**.
- **Fairness note:** Removing `Native_teacher` (`Fair-2`) drops QWK from **`0.3275 → 0.1064`** (Accuracy **`0.4773 → 0.4167`**). Because student evaluations may reflect linguistic/accent bias, **never use this model for automated hiring, firing, or compensation** — deploy only as a human-in-the-loop coaching & support-planning aid.

---

## Reproducibility & Quick Inference

1. Open `PRCP_1026_Teaching_Assistance_Advanced_Analysis.ipynb` in JupyterLab, VS Code, or Google Colab.
2. Keep `tae.csv` in the same folder (or update `DATA_PATH` in Cell 2).
3. **Requirements:** Python 3.10+, `numpy`, `pandas`, `scipy`, `scikit-learn >= 1.6`, `matplotlib`, `seaborn`, `joblib`.
4. **Load saved production model:**
   ```python
   import joblib, pandas as pd

   bundle = joblib.load("outputs/models/tae_production_model.joblib")
   row = pd.DataFrame([{"Native_bin": 0, "Summer_bin": 0, "Class_size": 30.0}])
   probs = bundle["pipeline"].predict_proba(row)[0]  # [P_Low, P_Med, P_High]
   ```

---

## Primary Citation
- Loh, W.-Y., & Shih, Y.-S. (1997). *Split Selection Methods for Classification Trees.* Statistica Sinica, 7, 815–840.
- Lim, T.-S., Loh, W.-Y., & Shih, Y.-S. (1999). *A Comparison of Prediction Accuracy, Complexity, and Training Time of Thirty-Three Old and New Classification Algorithms.* Machine Learning, 40, 203–228.
