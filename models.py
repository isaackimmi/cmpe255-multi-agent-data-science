"""Adult Income development models. The positive class is annual income over $50K."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# UCI Adult's 14 predictors. The census sampling weight is a recorded feature.
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def preprocessing():
    """Create fresh transformers so fitting one candidate cannot affect another."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def candidates(X):
    """Reject unexpected columns including the target and row identifiers."""
    expected = set(NUMERIC + CATEGORICAL)
    actual = set(X.columns)
    if actual != expected or X.columns.has_duplicates:
        raise ValueError(
            f"Expected 14 unique Adult features. Missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}."
        )
    estimators = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000, random_state=42),
        "forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=2
        ),
        "xgboost": XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1,
            tree_method="hist", random_state=42, n_jobs=2,
        ),
    }
    return {
        name: Pipeline([("preprocess", preprocessing()), ("model", estimator)])
        for name, estimator in estimators.items()
    }


def score(y, pred, prob):
    """Use native predictions for threshold metrics and P(>50K) for ROC AUC."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
