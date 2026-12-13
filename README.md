# Adult Income with Codex subagents

CMPE 255 · Isaac Kim · Fall 2026

A classifier that always predicts income at or below $50,000 gets **76.38% accuracy** on UCI Adult while missing every higher earner. Can a team of agents improve on that baseline and show how it kept the test data out of model selection?

**[Watch or download the 2:56 walkthrough](https://raw.githubusercontent.com/isaackimmi/cmpe255-multi-agent-data-science/main/video/walkthrough.mp4)** (MP4, synthetic narration) · [Transcript](video/transcript.md) · [Agent handoffs](evidence/handoffs.md) · [Final report](evidence/report.md)

## Official holdout

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Majority | 76.38% | 0.00% | 0.00% | 0.0000 | 0.5000 |
| XGBoost | 87.45% | 78.59% | 64.43% | 0.7081 | 0.9277 |

XGBoost found 2,478 of 3,846 higher earners, missed 1,368 and flagged 675 lower earners. The baseline never predicts positive, so we report undefined precision as zero. [Counts](results/holdout.csv) · [Row-level predictions](results/holdout_predictions.csv)

## Reproduce the run

Use Python 3.12 in the repository root. The first run downloads the checksum-verified UCI archive. On macOS install the OpenMP runtime with `brew install libomp` if XGBoost reports a missing libomp library. Commands below use a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py runs/demo
python verify.py runs/demo
```

Expect 26,048 training rows, 6,513 validation rows, XGBoost selected and “Holdout unopened.” Use a new directory on each run. To check the published evidence or replay the approved experiment, run

```bash
python verify.py results --final
python main.py runs/replay --approval evidence/approval.json
python verify.py runs/replay --final
```

The replay fits the selected model and baseline on all 32,561 development records before evaluating 16,281 test rows. The saved approval checks the source fingerprint, schema, split sizes and selected model. A changed experiment needs a fresh review. Repeating this published experiment provides a reproducibility check. Treat the test scores as known from this point forward.

## Demo the AI agents

Open this repository in Codex after setup. Use a new chat with subagents enabled and paste the prompt below. The Python commands above replay the numerical work without an LLM. The prompt exercises the agent handoffs.

> Read .agents/skills/income-orchestrator/SKILL.md and run a development-only demonstration with separate Codex subagents. Use the other project skills by path. Have the loader verify the split, the analyst explain the training chart, and the modeler check preprocessing and run .venv/bin/python main.py runs/live. Have a fresh critic independently verify the new validation predictions and issue GO or FIX FIRST. Stop before final evaluation. Save each agent's findings under runs/live/notes after main.py creates the directory. Use a fresh directory if runs/live exists. Leave published evidence, source and approvals untouched.

## How the model was chosen

1. The loader split adult.data by income class with seed 42. The analyst profiled only training rows. [Split](results/split.csv) · [Profile](results/profile.json)
2. Each pipeline learned numeric medians and scaling, categorical modes and one-hot categories from its own training rows. The 14 predictors exclude the target and row index. [Pipelines](models.py)
3. At default thresholds, validation F1 for income above $50K was 0.0000 for the majority baseline, 0.6734 for logistic regression, 0.7015 for random forest and **0.7224 for XGBoost**. We chose the highest F1 before test evaluation. [Comparison](results/validation.csv) · [Selection](results/selection.json)
4. The critic recomputed scores and examined seven matching feature profiles. Excluding them left F1 unchanged. [Critic](evidence/critic.md) · [Sensitivity](results/validation_distinct.csv) · [Approval](evidence/approval.json)
5. The reporter checked all final labels and inspected 26 test profiles matching development records. Removing them changed F1 to 0.7082. No tuning followed. [Report](evidence/report.md)

![Training share above $50K by weekly work hours](results/income_by_hours.png)

These unweighted associations describe a historical sample. The features include race and sex. Aggregate scores leave subgroup fairness and current applicability unresolved.

## Source and reuse

Barry Becker and Ronny Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We normalized missing values and labels, split rows and added predictions. Source row numbers start at zero within each file after skipping comments. [Loader and checksums](data.py)

We wrote the [seven skills](.agents/skills) for this project. Design references include [AI Data Science Team](https://github.com/business-science/ai-data-science-team), [DataMind](https://github.com/zjunlp/DataMind) and [Data Science Agent Skills](https://github.com/Emily2040/data-science-agent-skills).
