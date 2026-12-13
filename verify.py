"""Check saved evidence against UCI labels, the recorded split and the approved selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import FEATURES, load_test, load_train, split
from main import source_digest
from models import candidates


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_table(out, stage, frame, names):
    predictions = pd.read_csv(out / f"{stage}_predictions.csv", index_col="source_row")
    metrics = pd.read_csv(out / f"{stage}.csv", index_col="model")
    check(set(metrics.index) == set(names) and metrics.index.is_unique, stage + " models")
    check(predictions.actual.equals(frame.income), stage + " source labels or row order")
    for name in names:
        y = predictions.actual
        pred = predictions[name]
        prob = predictions[name + "_prob"]
        check(prob.between(0, 1).all(), name + " probability bounds")
        check((pred == (prob > 0.5).astype(int)).all(), name + " threshold")
        if name == "dummy":
            check((prob == 0).all(), "majority baseline")
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = len(y) - tp - fp - fn
        expected = dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp + tn) / len(y),
                        precision=tp / max(1, tp + fp), recall=tp / (tp + fn),
                        f1=2 * tp / (2 * tp + fp + fn), roc_auc=roc_auc_score(y, prob))
        for field, value in expected.items():
            check(np.isclose(metrics.loc[name, field], value, rtol=0, atol=1e-8),
                  f"{stage} {name} {field} mismatch")
    print(f"PASS {stage} | {len(frame):,} labels and {len(names)} model(s)")
    return metrics


def verify(out, final):
    dev = load_train()
    train, valid = split(dev)
    recorded = pd.read_csv(out / "split.csv", index_col="source_row").partition
    check(recorded.index.equals(dev.index), "source IDs")
    check((recorded == np.where(dev.index.isin(valid.index), "validation", "train")).all(),
          "split differs from seed 42")
    lock = json.loads((out / "selection.json").read_text())
    check(lock["source"] == source_digest() and lock["features"] == FEATURES, "source or schema")
    check(lock["train"] == len(train) and lock["validation"] == len(valid), "partition sizes")
    profile = json.loads((out / "profile.json").read_text())
    check(profile["rows"] == len(train) and profile["missing_counts"] == train.isna().sum().to_dict(),
          "training profile")
    metrics = verify_table(out, "validation", valid, candidates(train[FEATURES]))
    winner = metrics.drop(index="dummy").f1.idxmax()
    check(lock["winner"] == winner, "validation selection")
    shared = pd.MultiIndex.from_frame(valid[FEATURES]).isin(pd.MultiIndex.from_frame(train[FEATURES]))
    verify_table(out, "validation_distinct", valid.loc[~shared], [winner])
    if final:
        approval = json.loads(Path("evidence/approval.json").read_text())
        check(approval["decision"] == "GO" and approval["selection"] == lock, "critic approval")
        verify_table(out, "holdout", load_test(), ["dummy", winner])
    print("PASS split, training profile, source and F1 selection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--final", action="store_true", help="Also verify released holdout scores")
    args = parser.parse_args()
    verify(args.out, args.final)
