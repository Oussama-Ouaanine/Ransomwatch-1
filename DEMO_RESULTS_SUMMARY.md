# RansomWatch — archived independent demo sample results

> **Archived sample result:** These metrics apply only to the previous fixed 65-session demo sample (`data/demo_unseen_*`). The new `scripts/generate_unseen_demo.py` creates a fresh dataset on each run, so its metrics will be different. Recompute them from the newly generated ground-truth file; do not present this archived table as the result of a new run.

# Independent demo dataset — actual run summary

- Independent sessions: **65**
- Windows: **1,193**
- Ground-truth windows: benign **652**, simulated mass-modification **541**
- Shared session IDs with development corpus: **0**

## Window-level results

| Model | Precision | Recall | Specificity | F1 | ROC-AUC | Average Precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 | 0.4535 | 0 | 541 |
| Random Forest | 0.9429 | 0.8854 | 0.9555 | 0.9133 | 0.9829 | 0.9816 | 29 | 62 |
| XGBoost | 0.9412 | 0.8872 | 0.9540 | 0.9134 | 0.9822 | 0.9811 | 30 | 61 |

## Session-level results

A session is counted as alerted after **two adjacent positive windows**.

| Model | Precision | Recall | Specificity | F1 | False-positive sessions | False-negative sessions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0 | 25 |
| Random Forest | 0.9259 | 1.0000 | 0.9500 | 0.9615 | 2 | 0 |
| XGBoost | 0.8621 | 1.0000 | 0.9000 | 0.9259 | 4 | 0 |

## Interpretation

- On this independent synthetic sample, both learned models detected all 25 simulated attack sessions using the two-consecutive-window rule.
- Random Forest generated 2 benign-session alerts; XGBoost generated 4. In this sample, Random Forest therefore has better session-level specificity/precision.
- At window level, Random Forest and XGBoost have nearly identical F1. Do not claim a universal winner based on this one generated sample.
- The `bulk_edit` benign scenario caused most of the false alarms. This is valuable evidence: legitimate bulk editing can resemble mass modification and remains a limitation to discuss.
- The Baseline predicts all windows benign because its prior score is below the fixed 0.50 decision threshold. It misses all simulated attacks, as expected from a weak reference model.

These are descriptive results on held-out synthetic sessions. Do not tune the model or thresholds on this demo set after seeing these results; that would turn it into development data.
