---
name: income-modeling
description: Select an Adult classifier using development data only.
---

Fix positive class >50K, default decision thresholds and highest validation F1 in advance. Compare a majority dummy, logistic regression, random forest and XGBoost. Fit pipelines on train only. Record accuracy, precision, recall, F1, ROC AUC and confusion counts. Freeze winner before any holdout access. Send code and metrics to the critic.
