# Transition State Energy Prediction — Model Comparison Results

This document summarizes model performance across four experiment configurations, evaluated using three cross-validation strategies: **LOCO** (Leave-One-Catalyst-Out), **Stratified K-Fold** (5-fold, stratified by catalyst), and **Randomized K-Fold** (5-fold, shuffled).

# Experiment Configurations

| Configuration | Feature Set |
|---|---|
| Catalyst only | Catalyst-level descriptors only |
| Structural + Fingerprint only | Structural descriptors + molecular fingerprints, no catalyst features |
| **Catalyst + Structural + Fingerprint (decorrelated)** | Full feature set with highly correlated features dropped |
| Ensembles | Voting / Stacking of top 5, 3, and 2 models, built on the decorrelated feature set |

---

## 1. Catalyst-Only Features

Catalyst descriptors alone carry almost no predictive signal for this target — every model hovers around **R2 ≈ 0**, meaning predictions are barely better than guessing the mean.

| Model | LOCO R2 | Stratified R2 | Randomized R2 |
|---|---|---|---|
| linear_regression | -5.1e+27 ⚠️ | -0.028 | -0.021 |
| ridge | -0.055 | -0.013 | -0.012 |
| lasso | -0.048 | -0.008 | -0.025 |
| random_forest | -0.053 | -0.015 | -0.012 |
| svr | -0.055 | -0.010 | -0.024 |
| xgboost | -0.030 | -0.013 | -0.012 |
| lightgbm | -0.041 | -0.013 | -0.012 |
| catboost | -0.050 | -0.013 | -0.012 |
| mlp | -3.672 | -0.020 | -0.016 |
| extra_trees | -0.054 | -0.013 | -0.012 |
| decision_tree | -0.098 | -0.013 | -0.012 |

**⚠️ Anomaly:** `linear_regression` produces an astronomically large negative R2 (LOCO) and MAE/RMSE in the trillions. This is a numerical stability issue, not a real result — catalyst-only features are highly collinear with only 5 catalysts in the data, which makes the design matrix near-singular for ordinary least squares. Ridge/Lasso (regularized variants) don't show this blow-up, confirming it's a collinearity artifact, not signal.

**Takeaway:** catalyst identity/descriptors alone cannot predict transition state energy. Reaction-specific structural information is necessary.

---

## 2. Structural + Fingerprint Only (no catalyst)

Dropping catalyst features but keeping structural + molecular fingerprint features recovers real signal — R2 climbs into the **0.2–0.37** range for most models.

| Model | LOCO R2 | Stratified R2 | Randomized R2 |
|---|---|---|---|
| linear_regression | 0.224 | 0.268 | 0.250 |
| ridge | 0.287 | 0.345 | 0.327 |
| lasso | -0.048 ⚠️ | -0.008 | -0.025 |
| random_forest | 0.365 | 0.324 | 0.237 |
| svr | 0.335 | 0.343 | 0.269 |
| xgboost | 0.309 | 0.224 | 0.108 |
| **lightgbm** | **0.371** | 0.348 | 0.274 |
| catboost | 0.353 | 0.317 | 0.212 |
| mlp | 0.239 | 0.297 | 0.198 |
| extra_trees | 0.328 | 0.202 | 0.109 |
| decision_tree | 0.310 | 0.141 | 0.046 |

**⚠️ Anomaly:** `lasso` gives near-identical, near-zero R2 in every configuration (catalyst-only, structural+FP-only, and decorrelated — see below). This strongly suggests Lasso's regularization strength (`alpha`) is too high across all runs, driving every coefficient to zero and effectively predicting the mean regardless of which features are given. Worth re-tuning `alpha` over a wider/lower range specifically for Lasso.

**Takeaway:** structural + fingerprint features alone explain meaningfully more variance than catalyst features alone, but performance is still modest — catalyst information is complementary, not redundant.

---

## 3. Catalyst + Structural + Fingerprint (Decorrelated) — Best Individual Result

Combining all feature families (after dropping highly correlated features) gives the strongest individual-model results, with R2 reaching **~0.60–0.70**.

| Model | LOCO R2 | Stratified R2 | Randomized R2 |
|---|---|---|---|
| linear_regression | -3.4e+23 ⚠️ | 0.627 | 0.618 |
| ridge | 0.602 | 0.629 | 0.616 |
| lasso | -0.048 ⚠️ | -0.008 | -0.025 |
| random_forest | 0.637 | 0.651 | 0.612 |
| svr | 0.567 | 0.656 | 0.606 |
| xgboost | 0.625 | 0.623 | 0.586 |
| lightgbm | 0.617 | 0.665 | 0.632 |
| **catboost** | **0.662** | **0.700** | **0.668** |
| mlp | 0.334 | 0.589 | 0.541 |
| extra_trees | 0.655 | 0.663 | 0.602 |
| decision_tree | 0.330 | 0.363 | 0.301 |

**CatBoost is the strongest single model across all three CV strategies** — it has the highest R2 and lowest MAE/RMSE in LOCO, Stratified, and Randomized evaluation alike. Extra Trees and Random Forest are close runners-up.

**⚠️ Same anomalies persist:** `linear_regression`'s LOCO result is again numerically unstable (multicollinearity with a very small 5-catalyst dataset), and `lasso` is still stuck near-zero everywhere.

---

## 4. Ensemble Results (built on decorrelated features)

Ensembles combine the top-5 / top-3 / top-2 models (ranked by average R2: CatBoost, Extra Trees, LightGBM, Random Forest, Ridge) using **Voting** (simple averaging) and **Stacking** (meta-learner on base predictions).

| Ensemble | Base Models | LOCO R2 | Stratified R2 | Randomized R2 |
|---|---|---|---|---|
| voting_top5 | catboost, extra_trees, lightgbm, random_forest, ridge | **0.677** | 0.700 | 0.668 |
| stacking_top5 | catboost, extra_trees, lightgbm, random_forest, ridge | 0.653 | **0.706** | **0.679** |
| voting_top3 | catboost, extra_trees, lightgbm | 0.668 | 0.694 | 0.656 |
| stacking_top3 | catboost, extra_trees, lightgbm | 0.655 | 0.696 | 0.660 |
| voting_top2 | catboost, extra_trees | 0.665 | 0.691 | 0.653 |
| stacking_top2 | catboost, extra_trees | 0.655 | 0.693 | 0.660 |

# Best Single Model vs Best Ensemble

| Strategy | Best Single Model | Best Ensemble | Improvement |
|---|---|---|---|
| LOCO | CatBoost — 0.662 | voting_top5 — 0.677 | +0.015 |
| Stratified | CatBoost — 0.700 | stacking_top5 — 0.706 | +0.006 |
| Randomized | CatBoost — 0.668 | stacking_top5 — 0.679 | +0.011 |

**Takeaway:** ensembling gives a small, consistent boost over the best single model (CatBoost) across all three CV strategies — roughly +0.01 to +0.02 R2. `voting_top5`/`stacking_top5` (using all 5 top models) generally beats the smaller top3/top2 ensembles, suggesting diversity among base learners helps more than dropping to only the strongest 2–3 models. Voting tends to win on LOCO; Stacking tends to win on Stratified and Randomized.

---

# Cross-Strategy Observations

- **Stratified R2 is consistently the highest**, followed by Randomized, then LOCO — expected, since LOCO is the hardest generalization test (fully unseen catalyst) while Stratified/Randomized folds still let the model see similar catalysts during training.
- **CatBoost is the single most robust model** — top or near-top performer in every configuration and every strategy.
- **Catalyst descriptors alone are not predictive**; they only add value when combined with structural/fingerprint features.
- **Ensembling helps modestly but consistently** — not a dramatic jump, but a reliable few points of R2 across all three CV strategies.

# Known Issues to Revisit

1. **Lasso** appears to collapse to a near-constant prediction (~0 R2) in every single configuration — its `alpha` search range likely needs to be lowered/widened and re-tuned.
2. **Linear Regression under LOCO** produces numerically unstable, meaningless results due to multicollinearity in a small (5-catalyst) dataset — either regularize (use Ridge instead) or drop more correlated features before fitting plain OLS.