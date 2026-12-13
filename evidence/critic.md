# Independent validation review

**GO for one official test evaluation.** I reviewed runs/review2 with the [income-critic skill](../.agents/skills/income-critic/SKILL.md). The selected model is XGBoost. No changes are required before evaluation. I used only adult.data and development outputs.

## Data and fit boundaries

I regenerated the stratified split with seed 42 and compared every row ID with split.csv. All 32,561 IDs were unique and assigned once. Every validation label matched its source row. The training set had 6,273 positives among 26,048 rows (24.08%). Validation had 1,568 among 6,513 (24.07%).

In data.py, income above $50,000 maps to 1. In main.py, only 14 predictors reach the pipelines. Income and row IDs are excluded. Exploration uses training rows. Each candidate in models.py gets fresh imputers, a scaler and an encoder fitted on training rows only. Validation uses prediction methods. The final evaluation checks approval against the selection, including a source digest I independently verified, before refitting the baseline and winner on development data and loading adult.test.

## Independent scoring

I counted label pairs in validation_predictions.csv, calculated the threshold metrics from those counts and used average probability ranks for ROC AUC. All four rows of validation.csv agreed within 1e-10. The majority baseline predicted only negatives, giving 75.93% accuracy and zero positive recall. Validation F1 was 0 for the baseline, 0.6734 for logistic regression, 0.7015 for random forest and **0.7224 for XGBoost**. The winner detected 1,046 positives, missed 522 and raised 282 false alarms. Its ROC AUC was 0.9300.

Seven validation rows matched training rows on all 14 predictors when missing values counted as equal. All seven were true negatives for XGBoost. I verified the remaining 6,506 IDs and predictions against validation_distinct_predictions.csv and recomputed the scores. Accuracy moved from 87.66% to 87.64%. F1 stayed unchanged because it excludes true negatives.

## Limits

Matching predictors do not establish identity. The split cannot guarantee that people or households are independent. One validation split supports the model choice but leaves uncertainty about the size of its advantage. Results are unweighted, include race and sex as predictors and do not establish fairness or suitability for present-day decisions.

## Replay approval

**GO for replay.** After removal of the unused dependency, a fresh independent review reproduced the stratified split and validation scores. The development predictions matched the original files byte for byte. Only the source fingerprint changed in the [selection record](../results/selection.json). The [approval](approval.json) now covers that fingerprint.
