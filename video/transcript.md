# Adult Income walkthrough

Synthetic narration using the macOS Samantha system voice. Times refer to the accompanying MP4.

## 0:00 · The prediction task

A classifier that always guesses the lower income group gets almost seventy six percent accuracy. But it misses every single person earning over fifty thousand dollars in validation. This UCI Adult project asks whether a team of Codex agents can build a better classifier and demonstrate that the improvement holds up on unseen records.

## 0:19 · Codex workflow

The supervisor assigns each task using a SKILL.md file. For example, the modeling skill says to select by validation F1 and keep the test file closed. The independent critic checks what actually happened using the source code and saved predictions. The handoffs are in the evidence folder. Python scripts replay the calculations separately from the Codex conversations.

## 0:42 · Data boundaries

The loader verifies the archive against a saved checksum. It splits the development file eighty twenty with a fixed seed. Stratification keeps the share of higher incomes near twenty four percent in both groups. The official test file stays separate until the critic approves the selection.

## 0:59 · Training data

Look at the forty hour group. About twenty two percent earned above the threshold. That share rises to nearly forty five percent for fifty to fifty nine hours, then falls for the longest hours. These are unweighted observations. Differences in occupation or education could help explain the pattern, so this chart cannot establish cause and effect.

## 1:19 · Leakage prevention

Occupation is missing in nearly fifteen hundred training records. The categorical pipeline learns the most common occupation from training and uses that value to fill gaps. One hot encoding handles unfamiliar categories at prediction time. Numerical columns use training medians and scaling. Keeping these steps inside each pipeline prevents validation rows from influencing the transformations.

## 1:43 · Model selection

F1 combines precision and recall for the higher income class. XGBoost wins with a validation F1 of point seven two two four. The loader also found seven validation rows whose features matched training records. Removing those seven from scoring leaves the winning F1 unchanged to four decimal places. Matching features alone cannot establish that two rows describe the same person.

## 2:06 · Official holdout

After approval, the script refits the winner and the baseline on all development rows. On the official holdout, XGBoost identifies 2,478 higher incomes and misses 1,368. It also flags 675 lower incomes incorrectly. Of the people it flags, about 79% actually earned over fifty thousand dollars. It catches about 64% of everyone in that group.

## 2:33 · Reproduction

To check the project, activate the environment described in the read me and run this command in a fresh output folder. Verify the winning F1 and inspect the critic report. The default run stops before the holdout. The results are specific to a historical census sample, including sensitive features. They cannot establish fairness or accuracy for people today.
