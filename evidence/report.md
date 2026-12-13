# Adult Income | Final evaluation

XGBoost identified **2,478 of 3,846** people whose reported annual income exceeded $50,000. It missed 1,368 and incorrectly classified 675 people as earning above the threshold. The majority baseline achieved 76.38% accuracy while missing every higher earner. That gap explains why we selected by positive-class F1.

## Selection and release

XGBoost led on 6,513 validation rows with F1 of 0.7224, ahead of random forest (0.7015) and logistic regression (0.6734). After the critic approved the frozen selection, the workflow refit XGBoost and the baseline on all 32,561 development rows and evaluated both on 16,281 official test rows. [Validation](../results/validation.csv) · [Selection](../results/selection.json) · [Approval](approval.json)

| Official holdout | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Majority | 76.38% | 0.00% | 0.00% | 0.0000 | 0.5000 |
| XGBoost | 87.45% | 78.59% | 64.43% | 0.7081 | 0.9277 |

The baseline made zero positive predictions, so the scoring convention assigns zero to undefined precision. [Holdout scores](../results/holdout.csv)

## How much did matching records matter?

As a post hoc check, I joined the test rows against distinct development profiles on all 14 predictors, treating missing values as equal. I aligned the saved predictions by source row and verified every label. Excluding the 26 matches removed 20 true negatives, three true positives and three false negatives. On the remaining 16,255 rows, XGBoost scored 87.45% accuracy and 0.7082 F1. The baseline scored 76.38% accuracy and zero F1. This check used the same predictions and left the full holdout as the primary result. [Overlap count](../results/overlap.json) · [Predictions](../results/holdout_predictions.csv)

Matching profiles cannot establish identity. These unweighted results describe the 1994 Census sample. Income distributions have changed since then, and the aggregate scores leave subgroup performance untested.
