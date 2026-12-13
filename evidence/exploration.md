# Training data handoff

The exploration agent followed [income-exploration](../.agents/skills/income-exploration/SKILL.md) and ran `explore(train, out)` on the seed-42 training partition from `data.split`. The six weekly hours groups in `profile.json` account for all 26,048 training rows and all 6,273 positive labels. The chart is `income_by_hours.png`.

- **Baseline.** 19,775 records earned at most $50,000. A classifier that always picks that group would score 75.92% training accuracy while missing everyone above $50,000. Compare positive-class F1 and recall alongside accuracy.
- **Preparation.** Occupation has 1,479 missing values, workclass has 1,473 and native country has 458. Fit categorical imputation inside each training pipeline. The counts refer to cells and may overlap across rows.
- **Hours.** Exactly 40 hours accounts for 12,201 rows. Of these, 21.5% exceeded $50,000. The share reached 44.8% for 50–59 hours (3,080 rows), then fell to 40.2% for 60–99 hours (2,110 rows). These are unweighted associations in a historical sample. Differences in occupation and experience could explain part of this pattern.
