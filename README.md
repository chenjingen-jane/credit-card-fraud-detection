# Credit Card Fraud Detection: from balanced data to real-world imbalance

A fraud-detection model I first built on a balanced dataset for a Data Analysis Club project, then
rebuilt for real-world data where only **0.17%** of transactions are fraud. The rebuild shows why
accuracy and ROC-AUC mislead on rare events, and how SMOTE inside cross-validation and PR-AUC fix that.

| Notebook | Data | What it shows |
|---|---|---|
| [`v1_balanced_2023.ipynb`](v1_balanced_2023.ipynb) | Credit Card Fraud 2023 (balanced, ~50/50) | Original club project: HistGradientBoosting, RandomizedSearchCV, overfitting check |
| [`credit-card-fraud-detection.ipynb`](credit-card-fraud-detection.ipynb) | [ULB credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (0.17% fraud) | The rebuild: SMOTE in a CV pipeline, PR-AUC, 3-model comparison |

## Problem

Card fraud is rare but expensive. In the real dataset, 473 of 283,726 transactions are fraud. A model
that always says "not fraud" is 99.8% accurate and catches nothing. The goal: catch as much fraud as
possible without flooding analysts with false alarms.

## Approach (v2)

1. **Clean:** removed 1,081 duplicate transactions (so copies can't sit in both train and test) and the `Time` column.
2. **EDA:** per-feature distributions by class, a correlation heatmap, and a fraud-vs-normal correlation-difference ranking.
3. **Split first:** 80/20 stratified split; `RobustScaler` fitted on the training data only.
4. **SMOTE inside the cross-validation pipeline** (`imblearn` Pipeline), so synthetic fraud cases are created
   only from each training fold and never leak into validation folds.
5. **Tuning:** RandomizedSearchCV over HistGradientBoosting, scored by **PR-AUC** (`average_precision`), not ROC-AUC.
6. **Comparison:** tuned HistGradientBoosting vs Random Forest vs XGBoost, all evaluated on the untouched test set.

## Results (test set: 95 frauds in 56,746 transactions, threshold 0.5)

| Model | Recall | Precision | PR-AUC |
|---|---|---|---|
| **Random Forest** | 0.800 | **0.916** | **0.824** |
| XGBoost | 0.811 | 0.700 | 0.820 |
| HistGradientBoosting (tuned) | 0.811 | 0.249 | 0.775 |

**Chosen model: Random Forest.** It catches 76 of 95 frauds with about 7 false alarms. HistGradientBoosting
catches 77 but raises 232 false alarms. The most important features (permutation importance, PR-AUC)
were V14, V11, V12 and V4.

## Threshold tuning (Random Forest)

Idea adapted from ["In depth skewed data classif. (93% recall acc now)"](https://www.kaggle.com/code/joparga3/in-depth-skewed-data-classif-93-recall-acc-now)
by joparga3: try several decision thresholds instead of the default 0.5.

| Threshold | Recall | Precision | Frauds caught (of 95) | False alarms |
|---|---|---|---|---|
| 0.1 | 0.863 | 0.339 | 82 | 160 |
| 0.2 | 0.811 | 0.670 | 77 | 38 |
| 0.3 | 0.811 | 0.802 | 77 | 19 |
| 0.4 | 0.811 | 0.875 | 77 | 11 |
| **0.5** | 0.800 | **0.916** | 76 | **7** |
| 0.6 | 0.758 | 0.960 | 72 | 3 |
| 0.7 | 0.716 | 0.958 | 68 | 3 |

The default 0.5 was already close to the best balance. Going down to 0.4 catches 1 more fraud for 4 more
false alarms. Going down to 0.1 catches 6 more but adds 153 false alarms. The last ~13 frauds look like normal
transactions to this model, so catching them needs better features, not a lower threshold.

## What I learned

- **Balanced data hides the real problem.** On the balanced 2023 dataset (v1), scores were near-perfect.
  On real 0.17% fraud data, the tuned model's PR-AUC was 0.78, and accuracy (99.6%) said almost nothing.
- **SMOTE must stay inside the training folds.** Putting it in an `imblearn` Pipeline keeps synthetic
  points out of validation and test data.
- **The overfitting check caught a real issue.** HistGradientBoosting scored PR-AUC 0.978 on training data
  but 0.776 on test data: SMOTE made it fit the training set too closely. Random Forest generalised better.
- **Highest recall isn't automatically best.** The right model depends on the cost of a missed fraud
  versus the cost of a false alarm.

## Run it

Open `credit-card-fraud-detection.ipynb` on Kaggle with the ULB dataset attached and run all cells
(about 10–15 minutes; the KDE plots and permutation importance are the slow parts).
Libraries: pandas, scikit-learn, imbalanced-learn, XGBoost, seaborn.

## Next steps

- Engineer features (e.g. spending patterns over time) to catch the frauds no threshold can reach.
- Reduce HistGradientBoosting overfitting (fewer iterations, stronger regularisation, or class weights instead of SMOTE).
- Serve the best model as an API with Docker and CI.
