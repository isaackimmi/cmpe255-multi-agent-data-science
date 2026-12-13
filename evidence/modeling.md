# Development handoff to the critic

I used [income-preparation](../.agents/skills/income-preparation/SKILL.md) and [income-modeling](../.agents/skills/income-modeling/SKILL.md) with [models.py](../models.py). Before fitting, I fixed the positive class at income above $50,000 and chose the highest validation F1 at each classifier's default decision threshold. F1 rewards identifying higher earners while penalizing false alarms. A majority vote can look accurate here while missing every positive case.

## Preparation checks

- Matched six numeric and eight categorical predictors to UCI's adult.names. Adding either income or row_id triggered a schema error.
- Fitted each pipeline independently on 26,048 training rows. Each scaler's sample counter matched that count. The 6,513 validation rows were used for scoring.
- Gave each fitted pipeline a copy of the first validation row with a missing age and an invented workclass. Each produced 105 transformed columns and a prediction. The workclass indicators were all zero and the learned category list stayed unchanged.

## Validation results

| Candidate | Accuracy | Precision | Recall | F1 | ROC AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | .7593 | .0000 | .0000 | .0000 | .5000 | 4,945 | 0 | 1,568 | 0 |
| Logistic regression | .8558 | .7406 | .6173 | .6734 | .9078 | 4,606 | 339 | 600 | 968 |
| Random forest | .8701 | .7852 | .6339 | .7015 | .9208 | 4,673 | 272 | 574 | 994 |
| XGBoost | .8766 | .7877 | .6671 | .7224 | .9300 | 4,663 | 282 | 522 | 1,046 |

The majority classifier predicted zero positive cases, so its undefined precision is reported as zero. XGBoost identified 52 more positive cases than random forest and raised 10 additional false alarms. I selected **XGBoost** for independent review and froze the settings in models.py. This comparison used adult.data only.
