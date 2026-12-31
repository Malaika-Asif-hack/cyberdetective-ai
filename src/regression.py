"""
regression.py — Module 3: investigation-duration regression (Lab 14).

Target: Simulated_Investigation_Duration (virtual minutes) produced by the
discrete-event investigation simulation in data_generator.py. Candidates:
Random Forest Regressor (preferred, Lab 14), Linear Regression (baseline)
and Gradient Boosting Regressor. Tuning uses GroupKFold on training families.

IMPORTANT: simulated durations are NOT validated estimates of real forensic
investigation time.
"""
from __future__ import annotations

import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config
from .classification import LOG_FEATURES, _log1p


def make_preprocessor() -> ColumnTransformer:
    other = [c for c in config.REGRESSION_FEATURES if c not in LOG_FEATURES]
    return ColumnTransformer([
        ("log_scaled", Pipeline([("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                                 ("scale", StandardScaler())]), LOG_FEATURES),
        ("scaled", StandardScaler(), other),
    ])


def candidate_models() -> dict:
    seed = config.RANDOM_SEED
    return {
        "Random Forest": (Pipeline([("prep", make_preprocessor()),
                                    ("reg", RandomForestRegressor(random_state=seed, n_jobs=1))]),
                          {"reg__n_estimators": [300], "reg__max_depth": [None, 14],
                           "reg__min_samples_leaf": [1, 3, 6]}),
        "Linear Regression": (Pipeline([("prep", make_preprocessor()), ("reg", LinearRegression())]), {}),
        "Gradient Boosting": (Pipeline([("prep", make_preprocessor()),
                                        ("reg", GradientBoostingRegressor(random_state=seed))]),
                              {"reg__n_estimators": [200, 400], "reg__max_depth": [2, 3],
                               "reg__learning_rate": [0.05, 0.1]}),
    }


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    mse = mean_squared_error(y, pred)
    return {"MAE": float(mean_absolute_error(y, pred)), "MSE": float(mse), "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y, pred)), "predictions": pred.tolist()}


def train_and_select(train: pd.DataFrame, test: pd.DataFrame, n_splits: int = 5, verbose: bool = True) -> dict:
    X_tr, y_tr, g = train[config.REGRESSION_FEATURES], train["Simulated_Investigation_Duration"], train["Scenario_Family"]
    X_te, y_te = test[config.REGRESSION_FEATURES], test["Simulated_Investigation_Duration"]
    cv = GroupKFold(n_splits=n_splits)
    results, fitted = {}, {}
    for name, (pipe, grid) in candidate_models().items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid or {"reg__fit_intercept": [True]}, cv=cv,
                          scoring="neg_mean_absolute_error", n_jobs=2)
        gs.fit(X_tr, y_tr, groups=g)
        fitted[name] = gs.best_estimator_
        m = evaluate(gs.best_estimator_, X_te, y_te)
        results[name] = {"best_params": gs.best_params_, "cv_MAE": float(-gs.best_score_),
                         "fit_seconds": round(time.time() - t0, 1), "test": m}
        if verbose:
            print(f"{name:18s} CV MAE={-gs.best_score_:.1f}  test MAE={m['MAE']:.1f} RMSE={m['RMSE']:.1f} "
                  f"R2={m['R2']:.3f}")
    best = min(results, key=lambda k: results[k]["cv_MAE"])
    return {"results": results, "selected": best, "model": fitted[best], "all_models": fitted}


def feature_importance(model) -> pd.Series:
    reg = model.named_steps["reg"]
    names = LOG_FEATURES + [c for c in config.REGRESSION_FEATURES if c not in LOG_FEATURES]
    if hasattr(reg, "feature_importances_"):
        return pd.Series(reg.feature_importances_, index=names).sort_values(ascending=False)
    return pd.Series(np.abs(reg.coef_), index=names).sort_values(ascending=False)


def predict_duration(model, features: dict) -> float:
    X = pd.DataFrame([{k: features[k] for k in config.REGRESSION_FEATURES}])
    return float(model.predict(X)[0])


def prediction_interval(model, features: dict, residuals: np.ndarray, q=(0.1, 0.9)) -> tuple[float, float]:
    """Empirical interval from test-set residual quantiles (simple, documented)."""
    p = predict_duration(model, features)
    lo, hi = np.quantile(residuals, q)
    return max(0.0, p + lo), p + hi


def plot_actual_vs_predicted(y, pred, title, path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.scatter(y, pred, s=12, alpha=0.55, color=config.PALETTE["primary"], edgecolor="none")
    lim = [0, max(np.max(y), np.max(pred)) * 1.05]
    ax.plot(lim, lim, "--", color=config.PALETTE["error"], lw=1.2, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Simulated duration (virtual minutes)")
    ax.set_ylabel("Predicted duration (virtual minutes)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(y, pred, path) -> None:
    res = np.asarray(y) - np.asarray(pred)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].hist(res, bins=40, color=config.PALETTE["accent"], edgecolor="white")
    axes[0].axvline(0, color=config.PALETTE["error"], ls="--")
    axes[0].set_title("Residual distribution")
    axes[0].set_xlabel("Actual − predicted (minutes)")
    axes[1].scatter(pred, res, s=10, alpha=0.5, color=config.PALETTE["primary"])
    axes[1].axhline(0, color=config.PALETTE["error"], ls="--")
    axes[1].set_title("Residuals vs predicted")
    axes[1].set_xlabel("Predicted (minutes)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results: dict, path) -> None:
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(names, [results[n]["test"]["MAE"] for n in names], color=config.PALETTE["primary"])
    axes[0].set_title("Test MAE (lower is better)")
    axes[1].bar(names, [results[n]["test"]["R2"] for n in names], color=config.PALETTE["accent"])
    axes[1].set_title("Test R² (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_model(model, path=None) -> None:
    joblib.dump(model, path or config.MODELS_DIR / "duration_regressor.joblib")


def load_model(path=None):
    return joblib.load(path or config.MODELS_DIR / "duration_regressor.joblib")
