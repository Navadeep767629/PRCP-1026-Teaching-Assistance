# PRCP-1026 — Teaching Assistant Evaluation: Executive Report

## 1. Project Overview & Clarification
- **Dataset:** University of Wisconsin–Madison Teaching Assistant Evaluation (`tae.csv`, 151 raw assignments × 6 attributes, 0 missing values).
- **Task Clarification:** While Task 2's prompt mentions *"students"*, the official specification (`PRCP-1026-Teaching Assistance.docx` & `tae.txt`) defines the target as **TA teaching performance evaluation scores** divided into 3 balanced ordinal tiers: `1 = Low`, `2 = Medium`, `3 = High`.
- **Citation:** Loh & Shih (1997), *Statistica Sinica* 7: 815–840; Lim, Loh & Shih (1999), *Machine Learning* 40: 203–228.

## 2. Task 1 — Forensic Data Quality & EDA Highlights
- **Exact & Block Duplication:** `41 / 151` (**27.2%**) exact duplicate rows (`81` participating rows; `110` unique complete records). Rows `1–39` vs. `40–78` are **38/39 identical** (only Row 9/48 flips `Semester` 1 vs. 2).
- **Irreducible Label Noise (Bayes Ceiling):** `4` feature combinations (`12` rows) share identical features yet carry contradictory labels, establishing a deterministic ceiling of **`146/151 = 96.69%`** on raw data.
- **Spurious Significance Illusion (Raw vs. Deduplicated):**
```
Index        Feature           Test DoF Stat (Raw) p-val (Raw) Cramer V (Raw) Stat (Dedup) p-val (Dedup) Cramer V (Dedup)           Verdict after Dedup
    0 Native_teacher     Chi-Square   2    12.1896      0.0023         0.2605       9.5871        0.0083           0.2635                 ROBUST SIGNAL
    1       Semester     Chi-Square   2    12.5874      0.0018         0.2655       8.9867        0.0112           0.2529                 ROBUST SIGNAL
    2     Instructor     Chi-Square  48    70.9303      0.0174         0.2755      45.6092        0.5713           0.0000         COLLAPSES (Spurious!)
    3         Course     Chi-Square  50    76.6201      0.0091         0.2970      56.0967        0.2570           0.1616         COLLAPSES (Spurious!)
    4     Class_size Kruskal-Wallis   2     1.5208      0.4675         0.0510       1.6995        0.4275           0.0146 Weak non-linear / tie-breaker
```
- **Confounding & Ceiling Interaction (`Native_teacher × Semester`, Deduplicated `N = 110`):**
```
Index       Native_label Semester_label Count Mean_Score Pct_Low Pct_Med Pct_High Mean_Class_Size
    0     Native English        Regular    18     2.3889 16.6667 27.7778  55.5556         35.4444
    1     Native English         Summer     7     2.5714 14.2857 14.2857  71.4286         24.5714
    2 Non-Native English        Regular    77     1.8182 41.5584 35.0649  23.3766         26.6364
    3 Non-Native English         Summer     8     2.6250  0.0000 37.5000  62.5000         17.5000
```
  Native English TAs are disproportionately assigned to Summer terms (`31.0%` vs `11.5%` raw, `p = 0.0189`), and the performance gap **disappears in Summer** (`2.63` vs `2.57 / 3`). Only the **Non-Native + Regular** segment (`n = 77`) averages below `2.0` (`1.82 / 3`).

## 3. Data-Leakage Audit (Naive Raw CV vs. GroupCV vs. Deduplicated 5×6 CV)
```
Index                Model Naive Raw CV (Leaked) Raw GroupCV (Leak-Free) Dedup 5x6 CV (Primary) Inflation (Naive - Dedup)
    2  Decision Tree (OHE)                0.6114                  0.3449                 0.3242                    0.2871
    1        KNN k=1 (OHE)                0.6134                  0.3772                 0.3318                    0.2816
    4    Extra Trees (OHE)                0.6301                  0.4505                 0.3833                    0.2468
    5 Gradient Boost (OHE)                0.6068                  0.3772                 0.3636                    0.2432
    3  Random Forest (OHE)                0.6146                  0.4101                 0.3788                    0.2358
    6        SVC RBF (OHE)                0.5272                  0.4039                 0.4045                    0.1227
    7         LogReg (OHE)                0.5361                  0.4637                 0.4409                    0.0952
    8   LogReg (TargetEnc)                0.4678                  0.4703                 0.4439                    0.0239
    0    Dummy (Most Freq)                0.3443                  0.3443                 0.3455                   -0.0012
```

## 4. Model Comparison Leaderboard (Leak-Free 5×6 Repeated Stratified CV, `N = 110`)
```
Index                               Model Accuracy Acc SD Bal Acc Macro-F1    QWK    MAE Within-1 Log-Loss ROC-AUC CV Time (s)
    0                    05. LDA (Core-3)   0.4742 0.0852  0.4732   0.4656 0.3283 0.6561   0.8697   1.0758  0.6154      0.8347
    1                 02. LogReg (Core-3)   0.4773 0.0844  0.4766   0.4674 0.3275 0.6606   0.8621   1.0654  0.6172      1.0955
    2         03. Ordinal LogReg (Core-3)   0.4742 0.0868  0.4736   0.4654 0.3237 0.6576   0.8682   1.0626  0.6173      1.0657
    3        16. Soft Voting (LR+Ord+LDA)   0.4758 0.0892  0.4748   0.4665 0.3207 0.6591   0.8652   1.0649  0.6169      2.2398
    4   04. LogReg Interaction (Core-Int)   0.4697 0.0799  0.4692   0.4479 0.3199 0.6848   0.8455   1.0747  0.6083      0.9645
    5     17. Stacking (LR+Ord+SVC -> LR)   0.4394 0.0614  0.4377   0.3830 0.2969 0.7394   0.8212   1.0744  0.5750     10.0814
    6         13. MLP Neural Net (Core-3)   0.4545 0.0813  0.4540   0.4433 0.2960 0.6864   0.8591   1.0767  0.5905      5.3989
    7       11. Extra Trees (d=4, Core-3)   0.4182 0.0727  0.4177   0.3794 0.2934 0.7394   0.8424   1.0778  0.5728      4.9356
    8             06. GaussianNB (Core-3)   0.4485 0.0758  0.4486   0.3534 0.2816 0.7697   0.7818   2.3625  0.5840      0.8192
    9        14. LogReg (TE-Full, w/ IDs)   0.4439 0.0922  0.4435   0.4307 0.2645 0.7076   0.8485   1.0902  0.5924      1.3113
   10     10. Random Forest (d=3, Core-3)   0.4076 0.0834  0.4056   0.3947 0.2571 0.7364   0.8561   1.1007  0.5529      6.2958
   11                07. SVC RBF (Core-3)   0.4167 0.0805  0.4167   0.4041 0.2326 0.7394   0.8439   1.1003  0.5142      0.9620
   12       15. LogReg (OHE-Full, w/ IDs)   0.4258 0.0783  0.4252   0.4168 0.2224 0.7273   0.8470   1.0792  0.6086      1.1507
   13 12. Gradient Boosting (d=2, Core-3)   0.3788 0.0927  0.3796   0.3679 0.1674 0.7758   0.8455   1.1395  0.5654      5.3760
   14     09. Decision Tree (d=3, Core-3)   0.3773 0.0715  0.3813   0.3296 0.1660 0.8212   0.8015   2.7632  0.5494      0.8344
   15                08. KNN k=9 (Core-3)   0.3758 0.1075  0.3760   0.3645 0.1411 0.8076   0.8167   1.8660  0.5525      0.9236
   16               01. Dummy (Most Freq)   0.3455 0.0223  0.3333   0.1710 0.0000 0.9818   0.6727  23.5922  0.5000      0.3551
```

## 5. Feature-Group-Aware 5-Fold CV (`ZERO` Feature-Vector Overlap)
```
Index                           Model GroupCV Acc GroupCV Macro-F1 GroupCV QWK GroupCV Log-Loss
    0     03. Ordinal LogReg (Core-3)      0.4727           0.4510      0.3229           1.0568
    1                05. LDA (Core-3)      0.4727           0.4510      0.3229           1.0708
    2    16. Soft Voting (LR+Ord+LDA)      0.4727           0.4510      0.3229           1.0596
    3             02. LogReg (Core-3)      0.4636           0.4461      0.3125           1.0611
    4    14. LogReg (TE-Full, w/ IDs)      0.4091           0.3959      0.2720           1.1004
    5            07. SVC RBF (Core-3)      0.4455           0.4396      0.2355           1.0954
    6 10. Random Forest (d=3, Core-3)      0.4091           0.4020      0.2331           1.0891
    7           01. Dummy (Most Freq)      0.3455           0.1710      0.0000          23.5922
```

## 6. Leave-One-Out CV Verification (`N = 110`)
```
Index                       Model LOOCV Acc LOOCV Macro-F1 LOOCV QWK LOOCV MAE LOOCV Log-Loss LOOCV ROC-AUC
    2    Soft Voting (LR+Ord+LDA)    0.4727         0.4698    0.3289    0.6636         1.0841        0.5577
    0      LogReg (Core-3, C=1.0)    0.4545         0.4491    0.3250    0.6818         1.0851        0.5563
    5 Random Forest (d=3, Core-3)    0.4273         0.4262    0.3220    0.6909         1.1174        0.4858
    1   OrdinalLR (Core-3, C=1.0)    0.4636         0.4618    0.3177    0.6727         1.0810        0.5558
    3    LogReg (Core-Int, C=0.5)    0.4364         0.4212    0.3018    0.7182         1.0938        0.5350
    4     LogReg (TE-Full, C=0.5)    0.3909         0.3831    0.2628    0.7455         1.1088        0.5494
    6           Dummy (Most Freq)    0.3455         0.1712    0.0000    0.9818        23.5922        0.5000
```

## 7. Statistical Significance (Pairwise Wilcoxon vs. Champion `Core-3 LogReg`)
```
Index                          Comparator Δ Accuracy (Champ - Comp) Δ QWK (Champ - Comp) Wilcoxon p (1-sided QWK) Sig @ α=0.05 Holm-Adjusted p Sig (Holm)
    0               01. Dummy (Most Freq)                    0.1318               0.3275                   0.0000        YES *          0.0000     YES **
    1 12. Gradient Boosting (d=2, Core-3)                    0.0985               0.1600                   0.0000        YES *          0.0002     YES **
    2     10. Random Forest (d=3, Core-3)                    0.0697               0.0703                   0.0011        YES *          0.0053     YES **
    3       15. LogReg (OHE-Full, w/ IDs)                    0.0515               0.1051                   0.0064        YES *          0.0257     YES **
    4        14. LogReg (TE-Full, w/ IDs)                    0.0333               0.0630                   0.0991    No (tied)          0.2974  No (tied)
    5        16. Soft Voting (LR+Ord+LDA)                    0.0015               0.0067                   0.1239    No (tied)          0.2477  No (tied)
    6         03. Ordinal LogReg (Core-3)                    0.0030               0.0037                   0.2755    No (tied)          0.2755  No (tied)
```

## 8. Bootstrap 95% Confidence Intervals (Champion LOOCV, `B = 2,000`)
```
Index   Metric Point Estimate (LOOCV) 95% CI Lower 95% CI Upper
    0 Accuracy                 0.4545       0.3636       0.5545
    1 Macro-F1                 0.4491       0.3547       0.5375
    2      QWK                 0.3250       0.1467       0.4884
    3      MAE                 0.6818       0.5545       0.8182
```

## 9. Production Recommendation & Scorecard
```
Index                          Model 5×6 CV Acc 5×6 QWK Macro-F1 Log-Loss         Inputs Required       Interpretability     Cold-Start Safe            Production Verdict
    0     LogReg (Core-3) ★ CHAMPION     0.4773  0.3275   0.4674   1.0654      3 (no fragile IDs)   Excellent (log-odds)          Yes (100%)          RECOMMENDED CHAMPION
    1 OrdinalLR (Core-3) — Runner-Up     0.4742  0.3237   0.4654   1.0626      3 (no fragile IDs) Excellent (cumulative)          Yes (100%)    Viable Ordinal Alternative
    2       Soft Voting (LR+Ord+LDA)     0.4758  0.3207   0.4665   1.0649      3 (no fragile IDs) Moderate (3-model avg)          Yes (100%) Tied perf., higher complexity
    3       LogReg (TE-Full, w/ IDs)     0.4439  0.2645   0.4307   1.0902 5 (IDs drift over time)               Moderate Partial (smoothing)   Not recommended (worse QWK)
    4    Random Forest (d=3, Core-3)     0.4076  0.2571   0.3947   1.1007                       3    Low (tree ensemble)                 Yes     Reject (overfits small N)
    5          Dummy (Most Frequent)     0.3455  0.0000   0.1710  23.5922                       0                Trivial                 Yes                 Baseline Only
```
- **Recommended Champion:** **Regularized Multinomial Logistic Regression on `Core-3` (`Native_bin`, `Summer_bin`, standardized `Class_size`)**.
- **Error Severity (LOOCV):** **`86.4%` Within-1 accuracy** (50 exact hits, 45 adjacent, 15 severe `Low↔High` flips = `13.6%`).
- **Why not `LDA (Core-3)`?** Virtually tied QWK (`0.3283` vs. `0.3275`), while `LogReg (Core-3)` leads on Accuracy, Macro-F1, Log-Loss, ROC-AUC, and exact log-odds interpretability without Gaussianity assumptions on binary inputs.

## 10. Algorithmic Fairness Audit & Ethical Guardrail
```
Index              Group Count (n) Actual % High Predicted % High Actual % Low Predicted % Low Group Accuracy Group QWK Mean E[Score] (1-3)
    0     Native English        25       60.0000         100.0000      16.0000          0.0000        60.0000    0.0000              2.3847
    1 Non-Native English        85       27.0588           9.4118      37.6471         56.4706        41.1765    0.1905              1.9086
```
```
Index                      Feature Policy Accuracy Macro-F1    QWK Log-Loss
    0        Core-3 (with Native_teacher)   0.4773   0.4674 0.3275   1.0654
    1 Fair-2 (Semester + Class_size ONLY)   0.4167   0.4065 0.1064   1.0756
```
- **Warning:** Severe Demographic Parity Gap (`P(High)`: **`+90.6 pp`** Native vs Non-Native; `P(Low)`: **`+56.5 pp`**). **Never deploy for automated hiring, firing, or compensation.** Use strictly as a human-in-the-loop coaching & support-planning aid.

## 10. Report on Challenges Faced (Summary)
1. **Exact & Block Duplication** (`41/151`, rows 1–39 ≈ 40–78) → Deduplication (`N=110`) + `StratifiedGroupKFold` audit.
2. **Contradictory Labels (Bayes Noise)** (`4` groups, `12` rows) → Quantified `96.69%` ceiling + 3-view sensitivity checks.
3. **Small Sample Variance** (`N=110`) → `5×6` Repeated Stratified CV + `LOOCV` + `2,000×` bootstrap CIs + Wilcoxon tests.
4. **High-Cardinality Sparse IDs** (`Instructor` 25, `Course` 26; `92.2%` empty pairs) → Ablated OHE, rare-OHE, `TargetEncoder`, and `Core-3`.
5. **Integer Encoding Trap** (`1/2` binaries, nominal IDs 1–26) → Recoded to `0/1` and dropped raw IDs.
6. **Confounding & Ceiling Interaction** (`Native_teacher × Semester`) → Stratified 2×2 table + Wald odds-ratio forest plot.
7. **Spurious Univariate Significance** (`Instructor` `p: 0.017 → 0.571`) → Dual Raw vs. Dedup hypothesis tests + bias-corrected Cramér's V.
8. **Ordinal Target Structure** (`Low < Medium < High`) → Custom Frank & Hall `OrdinalClassifier` + QWK / MAE / Within-1 metrics.
9. **Non-Normal `Class_size`** (`Shapiro p = 0.002`, mild outlier `66`) → Retained valid lecture size + `StandardScaler` inside CV.
10. **Linguistic Fairness & Missing Predictors** → Full fairness audit, `Fair-2` benchmark, and roadmap for true pedagogical features.
