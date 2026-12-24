# RansomWatch — model selection and evaluation report

## 1. Evaluation setup

The source window table contains **9,195 windows** from **520 sessions**. A deterministic 70/30 stratified split was made on `session_id`, not rows:

| Partition | Sessions | Windows |
|---|---:|---:|
| Train | 364 | 6,414 |
| Held-out test | 156 | 2,781 |

The held-out test contains 1,432 benign windows and 1,349 mass-modification windows. The training negative/positive ratio is **1.1684**.

All model selection and thresholds are based on the training partition. `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)` keeps every session inside one fold. The tuning score is **Average Precision (AP)**, which summarizes the precision-recall curve. A separate decision threshold is selected for each learned model by maximizing train-only out-of-fold F1.

## 2. Selected models and hyperparameters

### Baseline

- Estimator: `DummyClassifier`
- `strategy="prior"`
- Threshold: `0.50`
- Tuning: not applicable. It is a deliberately non-learning benchmark, not a competing feature-based classifier.

It outputs the same attack prior for every row. Since the attack prior is below 0.50, the baseline predicts every row as benign at the 0.50 threshold. This establishes a useful minimum reference.

### Random Forest

| Hyperparameter | Selected value | Why it was retained |
|---|---:|---|
| `n_estimators` | 100 | Best AP among the sampled configurations; more trees were tested, but did not improve the sampled best score |
| `max_depth` | 8 | Restricts tree complexity and reduces variance compared with unrestricted trees |
| `min_samples_split` | 2 | Best value among the sampled candidates |
| `min_samples_leaf` | 2 | Prevents leaves from being supported by a single observation |
| `max_features` | 0.7 | Injects feature diversity across trees |
| `class_weight` | `balanced_subsample` | Rebalances classes separately within each bootstrap sample |
| `random_state` | 42 | Reproducibility |

**Search evidence:** 8 randomized configurations × 4 grouped folds = 32 fits. The selected candidate achieved **0.986324 AP ± 0.003486** across folds. Mean train-fold AP was **0.992124**, giving a train–validation gap of **0.005800**.

### XGBoost

| Hyperparameter | Selected value | Why it was retained |
|---|---:|---|
| `n_estimators` | 200 | Best sampled validation AP; avoids unnecessary tree growth |
| `max_depth` | 4 | Moderate interaction complexity |
| `learning_rate` | 0.05 | Gradual boosting updates |
| `min_child_weight` | 1 | Best sampled value |
| `subsample` | 0.75 | Row sampling to add model diversity and reduce variance |
| `colsample_bytree` | 0.90 | Feature sampling per tree |
| `gamma` | 0.30 | Requires a positive loss reduction before adding a split |
| `reg_lambda` | 1 | L2 regularization |
| `scale_pos_weight` | 1.4604 | A tuned positive-class weight near the training class ratio |
| `random_state` | 42 | Reproducibility |

**Search evidence:** 24 randomized configurations × 4 grouped folds = 96 fits. The selected candidate achieved **0.986021 AP ± 0.003463**. Mean train-fold AP was **0.993075**, giving a train–validation gap of **0.007054**.

> “Optimal” here means **best among the configurations sampled by the stated randomized search**, not a proof of a global mathematical optimum. All candidate-level fold results are saved in `artifacts/random_forest_search_results.csv` and `artifacts/xgboost_search_results.csv`.

## 3. Why these settings are reasonable

Both tuned tree models have close cross-validation AP and similar fold dispersion. The validation scores are slightly below training scores, as expected; the gaps are modest (about 0.006 for Random Forest and 0.007 for XGBoost). This is a useful bias–variance check, not proof that overfitting is absent.

Random Forest uses a limited depth, a minimum leaf size of two, and feature subsampling. These choices constrain individual trees while maintaining diversity across the ensemble. XGBoost uses depth four, a low learning rate, subsampling, a split penalty, and L2 regularization to constrain boosting complexity.

## 4. Train-only threshold selection

The probability thresholds are selected on grouped out-of-fold predictions from the training partition. The test CSV is never used for threshold selection.

| Model | Threshold | OOF AP | OOF precision | OOF recall | OOF F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.5000 | 0.461095 | 0.0000 | 0.0000 | 0.0000 |
| Random Forest | 0.5062 | 0.984927 | 0.9504 | 0.9013 | 0.9252 |
| XGBoost | 0.5410 | 0.985226 | 0.9494 | 0.9064 | 0.9274 |

XGBoost has a slightly higher OOF F1, while Random Forest has the highest mean grouped-CV AP. Since AP is the declared primary selection criterion, Random Forest is selected as the default model. The small differences indicate that the two learned models are very close; the project should not claim a decisive universal winner.

## 5. Independent held-out test results

The following metrics were calculated on 2,781 windows from 156 sessions that were not used in training, hyperparameter search, or threshold selection.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.5149 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4851 |
| Random Forest | **0.9346** | 0.9325 | **0.9325** | **0.9325** | **0.9869** | **0.9882** |
| XGBoost | 0.9331 | **0.9349** | 0.9266 | 0.9308 | 0.9865 | 0.9880 |

### Confusion-matrix counts

Rows are true class; columns are predicted class.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 1,432 | 0 | 1,349 | 0 |
| Random Forest | 1,341 | 91 | 91 | 1,258 |
| XGBoost | 1,345 | 87 | 99 | 1,250 |

Random Forest has the higher test F1 and AP in this split, with an equal number of false positives and false negatives. XGBoost produces four fewer false positives but eight more false negatives. That trade-off may matter if false alarms and missed detections have different operational costs.

**Model selection was not performed on these test scores.** Random Forest was selected from the grouped-CV AP on the training partition; the test set is reported afterward as an independent check.

## 6. Figures for presentation

All figures are in `artifacts/figures/` as 300-DPI PNG and SVG:

- `eda_01_class_balance` — exact windows and sessions by class.
- `eda_02_event_mix_by_scenario` — exact action percentages and counts.
- `eda_03_univariate_feature_auc` — univariate feature separation.
- `eda_04_top_feature_distributions` — class medians and distributions.
- `model_01_grouped_cv_average_precision` — grouped-CV AP comparison.
- `model_02_train_validation_gap` — train/validation AP gap.
- `model_03_test_metrics` — held-out precision, recall, and F1.
- `model_04_global_feature_importance` — Random Forest and XGBoost global importance.
- `inference_01_confusion_matrices` — exact test confusion matrices.
- `inference_02_feature_importance` — inference notebook importance view.

## 7. Limits and safe interpretation

- Events and labels are synthetic and come from a small set of scripted scenarios.
- `mass_modification` is the only positive label; the classifier does not identify all ransomware behaviors.
- Windows from one session are correlated, so session-level splitting is essential. The notebooks preserve this rule.
- High AP on this dataset does not establish real-world detection performance. Independent benign user activity, backup software, and new attack variants are needed for external validation.
- Feature importance is descriptive. It does not establish causal explanations. XGBoost's row-level additive contributions are in log-odds space and should be interpreted as model contributions, not as proof of malicious intent.
