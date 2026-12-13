# Loading agent handoff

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

I passed only the training partition to exploration. Missing values there
affect occupation (1,479), workclass (1,473) and native-country (458).
Use training-fitted imputation and compare against the majority class.

## Source

Becker, B. and Kohavi, R. (1996). [Adult](https://doi.org/10.24432/C5XW20).
UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original ZIP](https://archive.ics.uci.edu/static/public/2/adult.zip).
The loader trims whitespace, treats question marks as missing and encodes
income above $50K as 1 and all other valid labels as 0.
