# Codex run record · December 13, 2026

The supervisor coordinated five Codex subagents. This is a summary of the run and the agents’ saved work. One modeler handled both preparation and training. Code development overlapped, while the critic and final evaluation ran in sequence.

| Role and skill | Assignment and evidence passed forward |
|---|---|
| Supervisor · [orchestration](../.agents/skills/income-orchestrator/SKILL.md) | Fixed the target, validation F1 rule, seed and file interfaces. Integrated the modules in [main.py](../main.py). |
| Loader · [loading](../.agents/skills/income-loading/SKILL.md) | Verify the UCI files and preserve source indices. Reported seven shared feature profiles, prompting a sensitivity check. [Details](#data-loading) |
| Analyst · [exploration](../.agents/skills/income-exploration/SKILL.md) | Use only the training frame. Identified missing occupation values and quantified the majority-class advantage. [Details](#training-data-exploration) |
| Modeler · [preparation](../.agents/skills/income-preparation/SKILL.md) and [modeling](../.agents/skills/income-modeling/SKILL.md) | Build fresh pipelines, test unseen categories, compare four models. Sent the XGBoost selection to review. [Details](#model-preparation-and-selection) |
| Independent critic · [audit](../.agents/skills/income-critic/SKILL.md) | Recreate the split, check prediction rows and recompute scores before test release. Returned [GO](critic.md) with [machine-readable approval](approval.json). |
| Supervisor | Repeated development under the reviewed source, confirmed the selection, refit the finalists and ran the official evaluation. [Scores](../results/holdout.csv) |
| Reporter · [reporting](../.agents/skills/income-reporting/SKILL.md) | Checked the released scores and computed the effect of 26 matching profiles. [Handoff](report.md) |

## Data loading

I followed [income-loading](../.agents/skills/income-loading/SKILL.md) and ran
`load_train()` and `split(df)` from [data.py](../data.py) with Python 3.12.
I checked the archive and both member hashes as bytes. I parsed only adult.data
during development. The loader checks the archive and requested member against
the SHA-256 values pinned in data.py on each read.

| Partition | Rows | Above $50K | Positive rate | Repeated full rows beyond first |
|---|---:|---:|---:|---:|
| Development | 32,561 | 7,841 | 24.081% | 24 |
| Training | 26,048 | 6,273 | 24.082% | 16 |
| Validation | 6,513 | 1,568 | 24.075% | 1 |

The 80/20 stratified split uses seed 42 and preserves zero-based source row
indices. No index appears on both sides. An inner join of validation against
distinct training feature vectors matched seven validation rows across all
14 fields. All seven also matched on income. The UCI file lacks individual
identifiers, so identical attributes alone cannot establish person identity.
Keep this overlap in mind when interpreting validation results.

I passed only the training partition to exploration.

### Source

Becker, B. and Kohavi, R. (1996). [Adult](https://doi.org/10.24432/C5XW20).
UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original ZIP](https://archive.ics.uci.edu/static/public/2/adult.zip).
The loader trims whitespace, treats question marks as missing and encodes
income above $50K as 1 and all other valid labels as 0.

## Training data exploration

The exploration agent followed [income-exploration](../.agents/skills/income-exploration/SKILL.md) and ran `explore(train, out)` on the seed-42 training partition from `data.split`. The six weekly hours groups in [profile.json](../results/profile.json) account for all 26,048 training rows and all 6,273 positive labels. [View the chart](../results/income_by_hours.png).

- **Baseline.** 19,775 records earned at most $50,000. A classifier that always picks that group would score 75.92% training accuracy while missing everyone above $50,000. Compare positive-class F1 and recall alongside accuracy.
- **Preparation.** Occupation has 1,479 missing values, workclass has 1,473 and native country has 458. Fit categorical imputation inside each training pipeline. The counts refer to cells and may overlap across rows.
- **Hours.** Exactly 40 hours accounts for 12,201 rows. Of these, 21.5% exceeded $50,000. The share reached 44.8% for 50–59 hours (3,080 rows), then fell to 40.2% for 60–99 hours (2,110 rows). These are unweighted associations in a historical sample. Differences in occupation and experience could explain part of this pattern.

## Model preparation and selection

I used [income-preparation](../.agents/skills/income-preparation/SKILL.md) and [income-modeling](../.agents/skills/income-modeling/SKILL.md) with [models.py](../models.py). Before fitting, I fixed the positive class at income above $50,000 and chose the highest validation F1 at each classifier's default decision threshold. F1 rewards identifying higher earners while penalizing false alarms. A majority vote can look accurate here while missing every positive case.

### Preparation checks

- Matched six numeric and eight categorical predictors to UCI's adult.names. Adding either income or row_id triggered a schema error.
- Fitted each pipeline independently on 26,048 training rows. Each scaler's sample counter matched that count. The 6,513 validation rows were used for scoring.
- Gave each fitted pipeline a copy of the first validation row with a missing age and an invented workclass. Each produced 105 transformed columns and a prediction. The workclass indicators were all zero and the learned category list stayed unchanged.

### Validation results

| Candidate | Accuracy | Precision | Recall | F1 | ROC AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | .7593 | .0000 | .0000 | .0000 | .5000 | 4,945 | 0 | 1,568 | 0 |
| Logistic regression | .8558 | .7406 | .6173 | .6734 | .9078 | 4,606 | 339 | 600 | 968 |
| Random forest | .8701 | .7852 | .6339 | .7015 | .9208 | 4,673 | 272 | 574 | 994 |
| XGBoost | .8766 | .7877 | .6671 | .7224 | .9300 | 4,663 | 282 | 522 | 1,046 |

The majority classifier predicted zero positive cases, so its undefined precision is reported as zero. XGBoost identified 52 more positive cases than random forest and raised 10 additional false alarms. I selected **XGBoost** for independent review and froze the settings in models.py. This comparison used adult.data only.

## Reproduction

The critical commands from the project root with the virtual environment active were

```bash
python main.py runs/review2
python verify.py runs/review2
# After the independent critic recorded GO
python main.py results --approval evidence/approval.json
python verify.py results --final
```

The published results directory contains the repeated development outputs plus the holdout files. Use fresh paths when reproducing this sequence. The approval is a workflow record, not a security boundary.
