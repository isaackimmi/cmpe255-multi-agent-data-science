"""Run from the project root. Each invocation writes a new directory."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from data import FEATURES, load_test, load_train, split
from explore import explore
from models import candidates, score


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def source_digest():
    digest = hashlib.sha256()
    for name in ("data.py", "models.py", "explore.py", "main.py", "requirements.txt"):
        digest.update(Path(name).read_bytes())
    return digest.hexdigest()


def evaluate(frame, estimators, out, stage):
    rows = []
    predictions = pd.DataFrame({"actual": frame.income})
    for name, model in estimators.items():
        labels = model.predict(frame[FEATURES])
        probs = model.predict_proba(frame[FEATURES])[:, 1]
        predictions[name] = labels
        predictions[name + "_prob"] = probs
        rows.append({"model": name, **score(frame.income, labels, probs)})
    predictions.to_csv(out / f"{stage}_predictions.csv", index_label="source_row")
    metrics = pd.DataFrame(rows).set_index("model")
    metrics.to_csv(out / f"{stage}.csv")
    print(stage.upper(), flush=True)
    print(metrics.round(4).to_string(), flush=True)
    return metrics


def develop(out):
    development = load_train()
    train, valid = split(development)
    assignment = pd.Series("train", index=development.index, name="partition")
    assignment.loc[valid.index] = "validation"
    assignment.to_csv(out / "split.csv", index_label="source_row")
    print(f"Train {len(train):,} | Validation {len(valid):,}", flush=True)
    explore(train.copy(), out)
    if json.loads((out / "profile.json").read_text())["rows"] != len(train):
        raise ValueError("Profile count differs from training size")
    models = candidates(train[FEATURES])
    for name, model in models.items():
        print("Fitting", name, flush=True)
        model.fit(train[FEATURES], train.income)
    metrics = evaluate(valid, models, out, "validation")
    winner = metrics.drop(index="dummy").f1.idxmax()
    seen = pd.MultiIndex.from_frame(train[FEATURES])
    distinct = valid.loc[~pd.MultiIndex.from_frame(valid[FEATURES]).isin(seen)]
    evaluate(distinct, {winner: models[winner]}, out, "validation_distinct")
    lock = dict(winner=winner, criterion="maximum validation F1", source=source_digest(),
                train=len(train), validation=len(valid), features=list(FEATURES))
    save_json(out / "selection.json", lock)
    print("Selected", winner, flush=True)
    return development, lock


def final_evaluation(development, lock, out, approval):
    reviewed = json.loads(approval.read_text())
    if reviewed.get("decision") != "GO" or reviewed.get("selection") != lock:
        raise ValueError("Review required. Source or selected model differs from approval.")
    models = candidates(development[FEATURES])
    finalists = {name: models[name] for name in ("dummy", lock["winner"])}
    for model in finalists.values():
        model.fit(development[FEATURES], development.income)
    joblib.dump(finalists[lock["winner"]], out / "winner.joblib", compress=3)
    print("Approved. Evaluating frozen choices on adult.test.", flush=True)
    test = load_test()
    evaluate(test, finalists, out, "holdout")
    seen = pd.MultiIndex.from_frame(development[FEATURES])
    overlap = pd.MultiIndex.from_frame(test[FEATURES]).isin(seen)
    save_json(out / "overlap.json", {"test_rows": len(test),
              "test_rows_matching_development_features": int(overlap.sum())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--approval", type=Path, help="Critic decision for final evaluation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data, selection = develop(args.out)
    if args.approval:
        final_evaluation(data, selection, args.out, args.approval)
    else:
        print("Development complete. Holdout unopened.")
