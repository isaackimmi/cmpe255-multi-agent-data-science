---
name: income-preparation
description: Build leakage-safe Adult preprocessing for the modeler.
---

Check the feature list against UCI metadata. Exclude income and row identifiers. Return an unfitted ColumnTransformer with numeric median imputation and scaling plus categorical imputation and one-hot encoding tolerant of unknown categories. Place it inside each estimator pipeline. Verify unseen values transform without refitting.
