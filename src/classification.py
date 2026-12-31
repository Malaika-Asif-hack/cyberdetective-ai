"""
classification.py — Module 2: multiclass incident-category classification (Lab 13).

Candidates: Support Vector Classifier (preferred, Lab 13), Random Forest and
multinomial Logistic Regression. Hyper-parameters are chosen with
StratifiedGroupKFold cross-validation on the TRAINING families only, so cases from one
scenario family never appear on both sides of a validation fold. The final
model is chosen by mean CV macro-F1 (not by test score), then evaluated once
on the held-out test families and on the never-seen demonstration set.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from . import config

LOG_FEATURES = ["failed_login_total", "file_access_total", "data_transfer_total_mb", "max_transfer_mb",
                "security_alert_total"]


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def make_preprocessor() -> ColumnTransformer:
    """Skewed volume features -> log1p -> scaling; other numeric -> scaling."""
    other = [c for c in config.CLASSIFICATION_FEATURES if c not in LOG_FEATURES]
    return ColumnTransformer([
        ("log_scaled", Pipeline([("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                                 ("scale", StandardScaler())]), LOG_FEATURES),
        ("scaled", StandardScaler(), other),
    ])


def candidate_models() -> dict[str, tuple[Pipeline, dict]]:
    seed = config.RANDOM_SEED
    return {
        "SVC (RBF)": (Pipeline([("prep", make_preprocessor()),
                                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                                            random_state=seed))]),
                      {"clf__C": [0.5, 2, 8, 32], "clf__gamma": ["scale", 0.01, 0.05]}),
        "Random Forest": (Pipeline([("prep", make_preprocessor()),
                                    ("clf", RandomForestClassifier(random_state=seed, n_jobs=1,
                                                                   class_weight="balanced"))]),
                          {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 12],
                           "clf__min_samples_leaf": [1, 3]}),
        "Logistic Regression": (Pipeline([("prep", make_preprocessor()),
                                          ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                                {"clf__C": [0.1, 1, 10]}),
    }


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = model.predict(X)
    labels = config.INCIDENT_CATEGORIES
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "report": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
        "report_text": classification_report(y, pred, labels=labels, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_and_select(train: pd.DataFrame, test: pd.DataFrame, n_splits: int = 5, verbose: bool = True) -> dict:
    """Tune every candidate with GroupKFold CV, select by CV macro-F1, test once."""
    X_tr, y_tr, g_tr = train[config.CLASSIFICATION_FEATURES], train["Incident_Category"], train["Scenario_Family"]
    X_te, y_te = test[config.CLASSIFICATION_FEATURES], test["Incident_Category"]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    results, fitted = {}, {}
    for name, (pipe, grid) in candidate_models().items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=2)
        gs.fit(X_tr, y_tr, groups=g_tr)
        fitted[name] = gs.best_estimator_
        test_metrics = evaluate(gs.best_estimator_, X_te, y_te)
        results[name] = {"best_params": gs.best_params_, "cv_f1_macro": float(gs.best_score_),
                         "cv_f1_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                         "fit_seconds": round(time.time() - t0, 1), "test": test_metrics}
        if verbose:
            print(f"{name:22s} CV macro-F1={gs.best_score_:.3f}  test acc={test_metrics['accuracy']:.3f} "
                  f"test macro-F1={test_metrics['f1_macro']:.3f}  params={gs.best_params_}")
    best = max(results, key=lambda k: results[k]["cv_f1_macro"])
    return {"results": results, "selected": best, "model": fitted[best], "all_models": fitted}


def predict_case(model, features: dict) -> dict:
    """Predict one case; return label and the model's class-probability estimates.

    Probabilities (Platt scaling for SVC, vote shares for Random Forest, softmax for
    Logistic Regression) are presented as *model confidence estimates*, not
    calibrated or verified probabilities.
    """
    X = pd.DataFrame([{k: features[k] for k in config.CLASSIFICATION_FEATURES}])
    label = model.predict(X)[0]
    proba = {}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        proba = {c: float(v) for c, v in zip(model.classes_, p)}
    return {"label": label, "probabilities": dict(sorted(proba.items(), key=lambda kv: -kv[1]))}


def plot_confusion(cm, labels, title, path) -> None:
    short = [config.CATEGORY_SHORT[l] for l in labels]
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="violet_forensic")
    ax.set_xticks(range(len(short)), short, rotation=30)
    ax.set_yticks(range(len(short)), short)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="#111019" if cm[i, j] > cm.max() / 2 else "#F5F4F8", fontsize=10)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: dict, path) -> None:
    names = list(results)
    cv = [results[n]["cv_f1_macro"] for n in names]
    te = [results[n]["test"]["f1_macro"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(x - 0.18, cv, 0.36, label="CV macro-F1 (train families)", color=config.PALETTE["primary"])
    ax.bar(x + 0.18, te, 0.36, label="Test macro-F1 (unseen families)", color=config.PALETTE["accent"])
    for i, (a, b) in enumerate(zip(cv, te)):
        ax.text(i - 0.18, a + 0.01, f"{a:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.18, b + 0.01, f"{b:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1-score")
    ax.set_title("Classifier comparison")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_model(model, path=None) -> None:
    joblib.dump(model, path or config.MODELS_DIR / "incident_classifier.joblib")


def load_model(path=None):
    return joblib.load(path or config.MODELS_DIR / "incident_classifier.joblib")


def to_jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
