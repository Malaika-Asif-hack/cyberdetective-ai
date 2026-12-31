"""
train.py — End-to-end training & evaluation script.

    python -m src.train            (from the project root)

Steps: load CSVs -> validate/clean -> case features -> family-group split ->
classification (SVC vs RF vs LR) -> regression (RF vs Linear vs GB) ->
evaluation on test families AND on the never-seen demonstration set ->
rule-engine accuracy vs ground truth -> save models, metrics and figures.
Every number written to outputs/metrics.json is computed here from real predictions.
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import classification as clf_mod
from . import config
from . import regression as reg_mod
from .preprocessing import build_feature_table, family_group_split, load_dataset


def eda_figures(table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    table["Incident_Category"].map(config.CATEGORY_SHORT).value_counts().sort_index().plot.bar(
        ax=axes[0], color=config.PALETTE["primary"], title="Cases per category")
    axes[1].hist(table["Simulated_Investigation_Duration"], bins=40, color=config.PALETTE["accent"], edgecolor="white")
    axes[1].set_title("Simulated investigation duration")
    axes[1].set_xlabel("virtual minutes")
    shorts = [config.CATEGORY_SHORT[c] for c in config.INCIDENT_CATEGORIES]
    groups = [np.log1p(table.loc[table["Incident_Category"] == c, "data_transfer_total_mb"]).values
              for c in config.INCIDENT_CATEGORIES]
    axes[2].boxplot(groups, showfliers=False)
    axes[2].set_xticks(range(1, len(shorts) + 1), shorts)
    axes[2].set_title("log(1 + outbound MB) by category")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "eda_overview.png", dpi=150)
    plt.close(fig)

    corr = table[config.REGRESSION_FEATURES + ["Simulated_Investigation_Duration"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr.values, cmap="violet_diverging", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("Feature correlation matrix")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_correlation.png", dpi=130)
    plt.close(fig)


def evaluate_rule_engine(data: dict, n_max: int = 400) -> dict:
    """Accuracy of the explainable rule engine's case conclusion vs simulation ground truth."""
    from .preprocessing import detect_contradictions, prepare_evidence
    from .reasoning_engine import reason_about_case

    ev, _ = prepare_evidence(data["evidence"])
    truth = data["investigation_outcomes"].set_index("Case_ID")["Incident_Category"]
    sessions = dict(tuple(data["sessions"].groupby("Case_ID")))
    y_true, y_pred = [], []
    for cid, g in list(ev.groupby("Case_ID"))[:n_max]:
        contra = detect_contradictions(g, sessions.get(cid))
        res = reason_about_case(g, contra)
        y_true.append(truth[cid])
        y_pred.append(res["conclusion"])
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {"n_cases": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=config.INCIDENT_CATEGORIES).tolist()}


def main() -> dict:
    t0 = time.time()
    config.set_global_seed()
    data = load_dataset()
    table = build_feature_table(data)
    table.to_csv(config.DATA_DIR / "case_features.csv", index=False)
    print(f"feature table: {table.shape}  ({time.time() - t0:.1f}s)")
    eda_figures(table)
    train, test = family_group_split(table)
    assert not set(train["Case_ID"]) & set(test["Case_ID"])
    assert not set(train["Scenario_Family"]) & set(test["Scenario_Family"])
    print(f"train cases={len(train)} families={train.Scenario_Family.nunique()} | "
          f"test cases={len(test)} families={test.Scenario_Family.nunique()}")

    # ---------------- classification ----------------
    c = clf_mod.train_and_select(train, test)
    best_c = c["model"]
    clf_mod.save_model(best_c)
    clf_mod.plot_confusion(c["results"][c["selected"]]["test"]["confusion_matrix"], config.INCIDENT_CATEGORIES,
                           f"{c['selected']} — test families", config.FIGURES_DIR / "confusion_matrix_test.png")
    clf_mod.plot_model_comparison(c["results"], config.FIGURES_DIR / "classifier_comparison.png")

    # ---------------- regression ----------------
    r = reg_mod.train_and_select(train, test)
    best_r = r["model"]
    reg_mod.save_model(best_r)
    pred = np.array(r["results"][r["selected"]]["test"]["predictions"])
    y = test["Simulated_Investigation_Duration"].values
    reg_mod.plot_actual_vs_predicted(y, pred, f"{r['selected']} — test families",
                                     config.FIGURES_DIR / "regression_actual_vs_predicted.png")
    reg_mod.plot_residuals(y, pred, config.FIGURES_DIR / "regression_residuals.png")
    reg_mod.plot_comparison(r["results"], config.FIGURES_DIR / "regressor_comparison.png")
    residuals = y - pred
    np.save(config.MODELS_DIR / "regression_test_residuals.npy", residuals)
    imp = reg_mod.feature_importance(best_r)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.head(12)[::-1].plot.barh(ax=ax, color=config.PALETTE["primary"])
    ax.set_title(f"{r['selected']} — top feature importances")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "regression_feature_importance.png", dpi=150)
    plt.close(fig)

    # ---------------- never-seen demonstration set ----------------
    unseen_data = load_dataset(config.DATA_DIR / "unseen")
    unseen = build_feature_table(unseen_data)
    unseen.to_csv(config.DATA_DIR / "unseen" / "case_features.csv", index=False)
    u_c = clf_mod.evaluate(best_c, unseen[config.CLASSIFICATION_FEATURES], unseen["Incident_Category"])
    u_r = reg_mod.evaluate(best_r, unseen[config.REGRESSION_FEATURES], unseen["Simulated_Investigation_Duration"])
    clf_mod.plot_confusion(u_c["confusion_matrix"], config.INCIDENT_CATEGORIES,
                           f"{c['selected']} — never-seen set", config.FIGURES_DIR / "confusion_matrix_unseen.png")
    examples = unseen.head(8).copy()
    examples["Predicted_Category"] = best_c.predict(examples[config.CLASSIFICATION_FEATURES])
    examples["Predicted_Duration"] = best_r.predict(examples[config.REGRESSION_FEATURES]).round(1)
    examples[["Case_ID", "Incident_Category", "Predicted_Category", "Simulated_Investigation_Duration",
              "Predicted_Duration"]].to_csv(config.OUTPUTS_DIR / "unseen_prediction_examples.csv", index=False)

    # ---------------- explainable rule engine vs ground truth ----------------
    test_ids = set(test["Case_ID"])
    test_data = {k: (v[v["Case_ID"].isin(test_ids)] if "Case_ID" in v else v) for k, v in data.items()}
    rules_eval = evaluate_rule_engine(test_data)
    print(f"rule engine on test families: acc={rules_eval['accuracy']:.3f} (n={rules_eval['n_cases']})")

    strip = lambda d: {k: v for k, v in d.items() if k != "predictions"}
    metrics = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "dataset": {"train_cases": len(train), "test_cases": len(test), "unseen_cases": len(unseen),
                    "train_families": int(train.Scenario_Family.nunique()),
                    "test_families": int(test.Scenario_Family.nunique()),
                    "evidence_records": int(len(data["evidence"])), "features_classification":
                        len(config.CLASSIFICATION_FEATURES), "features_regression": len(config.REGRESSION_FEATURES)},
        "classification": {"selected": c["selected"],
                           "candidates": {k: {**{kk: vv for kk, vv in v.items() if kk != "test"},
                                              "test": {kk: vv for kk, vv in v["test"].items() if kk != "report_text"}}
                                          for k, v in c["results"].items()},
                           "selected_report_text": c["results"][c["selected"]]["test"]["report_text"],
                           "unseen": {k: v for k, v in u_c.items() if k != "report_text"},
                           "unseen_report_text": u_c["report_text"]},
        "regression": {"selected": r["selected"],
                       "candidates": {k: {**{kk: vv for kk, vv in v.items() if kk != "test"}, "test": strip(v["test"])}
                                      for k, v in r["results"].items()},
                       "unseen": strip(u_r),
                       "residual_q10_q90": [float(np.quantile(residuals, 0.1)), float(np.quantile(residuals, 0.9))],
                       "feature_importance_top10": imp.head(10).round(4).to_dict()},
        "rule_engine_test": rules_eval,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(clf_mod.to_jsonable(metrics), f, indent=2)
    print(f"selected classifier: {c['selected']} | selected regressor: {r['selected']} | "
          f"unseen acc={u_c['accuracy']:.3f} unseen MAE={u_r['MAE']:.1f} R2={u_r['R2']:.3f}")
    print(f"done in {time.time() - t0:.1f}s")
    return metrics


if __name__ == "__main__":
    main()
