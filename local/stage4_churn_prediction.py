#!/usr/bin/env python3
"""Stage 4: Customer Churn Prediction & Explainability (scikit-learn).

Mirrors sql/02_bqml_churn_model.sql:
  - Uses the EXACT 22 input features + `churned` label from v_customer_churn_features.
  - Stratified 80/20 train/test split (mirrors DATA_SPLIT_METHOD='RANDOM', EVAL_FRACTION=0.2).
  - Addresses 19.3% class imbalance (mirrors AUTO_CLASS_WEIGHTS=TRUE).
  - Compares 4 candidate models:
      1. LogisticRegression (balanced)
      2. RandomForestClassifier (balanced)
      3. GradientBoostingClassifier (balanced sample weights)
      4. HistGradientBoostingClassifier (balanced)
  - Reports ROC-AUC, PR-AUC, Precision, Recall, F1, Accuracy, Log Loss, Confusion Matrix.
  - Computes Global Feature Importances (mirrors ML.GLOBAL_EXPLAIN).
  - Computes Local Per-Customer Feature Attributions for high-LTV accounts (>= $1,000)
    by measuring prediction shift under baseline feature masking (mirrors ML.EXPLAIN_PREDICT).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"
DB_PATH = GEN / "auraretail.db"

# Exact 22 feature columns from sql/02_bqml_churn_model.sql
CATEGORICAL_COLS = [
    "region",
    "age_band",
    "cust_tier_cd",
    "primary_channel",
    "chnl_src_id",
]
NUMERIC_COLS = [
    "tenure_days",
    "email_opt_in",
    "total_orders",
    "adjusted_orders",
    "return_rate",
    "net_lifetime_spend_usd",
    "avg_order_value_usd",
    "recency_days",
    "distinct_categories",
    "total_tickets",
    "escalated_tickets",
    "avg_resolution_hours",
    "avg_csat_score",
    "web_events_90d",
    "add_to_cart_90d",
    "checkout_starts_90d",
    "avg_session_sec_90d",
]
ALL_FEATURES = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "churned"


def make_preprocessor(sparse_output: bool = True) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output),
                CATEGORICAL_COLS,
            ),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def local_explain_occlusions(
    model: Pipeline,
    X_ref: pd.DataFrame,
    X_targets: pd.DataFrame,
    top_k: int = 3,
) -> list[list[dict]]:
    """Approximate local per-customer feature attributions via baseline replacement.

    For each feature column f, replace customer i's value with the training median
    (numeric) or mode (categorical) and measure delta_prob = P(i) - P(i with f masked).
    Positive delta means the customer's actual value pushes churn risk UP.
    """
    baseline_vals = {}
    for col in NUMERIC_COLS:
        baseline_vals[col] = float(X_ref[col].median())
    for col in CATEGORICAL_COLS:
        baseline_vals[col] = str(X_ref[col].mode().iloc[0])

    base_probs = model.predict_proba(X_targets)[:, 1]
    deltas = {}
    for col in ALL_FEATURES:
        X_masked = X_targets.copy()
        X_masked[col] = baseline_vals[col]
        masked_probs = model.predict_proba(X_masked)[:, 1]
        deltas[col] = base_probs - masked_probs

    explanations = []
    for i in range(len(X_targets)):
        row_contribs = [(col, float(deltas[col][i])) for col in ALL_FEATURES]
        row_contribs.sort(key=lambda pair: abs(pair[1]), reverse=True)
        explanations.append(
            [
                {
                    "feature": col,
                    "value": (
                        round(float(X_targets.iloc[i][col]), 3)
                        if col in NUMERIC_COLS
                        else str(X_targets.iloc[i][col])
                    ),
                    "attribution": round(val, 4),
                }
                for col, val in row_contribs[:top_k]
            ]
        )
    return explanations


def run_churn_modeling() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
    finally:
        conn.close()

    # Ensure zero leakage (explicit feature allowlist matching sql/02_bqml_churn_model.sql)
    assert "churned" not in ALL_FEATURES
    assert "customer_id" not in ALL_FEATURES

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )
    train_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    candidates: dict[str, tuple[Pipeline, dict]] = {
        "LogisticRegression_Balanced": (
            Pipeline([
                ("prep", make_preprocessor(sparse_output=False)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
            {},
        ),
        "RandomForest_Balanced": (
            Pipeline([
                ("prep", make_preprocessor(sparse_output=False)),
                ("clf", RandomForestClassifier(
                    n_estimators=250, max_depth=8, min_samples_leaf=10,
                    class_weight="balanced", random_state=42, n_jobs=-1,
                )),
            ]),
            {},
        ),
        "GradientBoosting_Weighted": (
            Pipeline([
                ("prep", make_preprocessor(sparse_output=False)),
                ("clf", GradientBoostingClassifier(
                    n_estimators=60, max_depth=4, learning_rate=0.08,
                    subsample=0.85, random_state=42,
                )),
            ]),
            {"clf__sample_weight": train_weights},
        ),
        "HistGradientBoosting_Balanced": (
            Pipeline([
                ("prep", make_preprocessor(sparse_output=False)),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=80, max_depth=5, learning_rate=0.08,
                    class_weight="balanced", random_state=42,
                )),
            ]),
            {},
        ),
    }

    # Naive baseline for comparison (predicting majority class 0)
    naive_metrics = evaluate_predictions(y_test, np.zeros_like(y_test, dtype=float))

    results = {}
    probs_by_model = {}
    fitted_models = {}

    for name, (pipe, fit_kwargs) in candidates.items():
        pipe.fit(X_train, y_train, **fit_kwargs)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        probs_by_model[name] = y_prob
        fitted_models[name] = pipe
        results[name] = evaluate_predictions(y_test, y_prob, threshold=0.5)

    # Select best model by ROC-AUC (tie-break by PR-AUC)
    best_name = max(results, key=lambda n: (results[n]["roc_auc"], results[n]["pr_auc"]))
    best_model = fitted_models[best_name]
    best_prob = probs_by_model[best_name]

    # Threshold tuning for balanced F1 on the best model
    best_thr, best_f1 = 0.5, results[best_name]["f1"]
    for thr in np.linspace(0.30, 0.75, 46):
        score = f1_score(y_test, (best_prob >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(round(thr, 2))
    best_tuned_metrics = evaluate_predictions(y_test, best_prob, threshold=best_thr)

    # Global Feature Importance (permutation importance on raw features -> clean, model-agnostic)
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=15, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    feat_imp_df = (
        pd.DataFrame({
            "feature": ALL_FEATURES,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    feat_imp_df.to_csv(OUT / "stage4_global_feature_importance.csv", index=False)

    # Local Explainability for high-LTV accounts (>= $1,000), mirroring sql/02_bqml_churn_model.sql
    high_ltv_mask = df.iloc[idx_test]["net_lifetime_spend_usd"].values >= 1000.0
    high_ltv_df = df.iloc[idx_test].loc[high_ltv_mask].copy()
    high_ltv_df["churn_probability"] = best_prob[high_ltv_mask]
    high_ltv_df["predicted_churned"] = (high_ltv_df["churn_probability"] >= best_thr).astype(int)
    top_risk_df = high_ltv_df.sort_values("churn_probability", ascending=False).head(25).copy()

    top_explanations = local_explain_occlusions(
        best_model, X_train, top_risk_df[ALL_FEATURES], top_k=3
    )
    top_risk_df["top_3_drivers"] = [
        "; ".join(f"{e['feature']}={e['value']} ({e['attribution']:+.3f})" for e in ex)
        for ex in top_explanations
    ]
    cols_export = [
        "customer_id", "region", "cust_tier_cd", "net_lifetime_spend_usd",
        "recency_days", "total_tickets", "escalated_tickets", "avg_csat_score",
        "churned", "predicted_churned", "churn_probability", "top_3_drivers",
    ]
    top_risk_export = top_risk_df[cols_export].copy()
    top_risk_export["churn_probability"] = top_risk_export["churn_probability"].round(4)
    top_risk_export.to_csv(OUT / "stage4_high_ltv_at_risk.csv", index=False)

    # Charts
    # 1. ROC & PR Curves + Confusion Matrix
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for name, y_prob in probs_by_model.items():
        RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, y_prob, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set_title("ROC Curves — Model Comparison")
    axes[1].axhline(y_test.mean(), color="k", linestyle="--", linewidth=0.8, label=f"Baseline ({y_test.mean():.2f})")
    axes[1].set_title("Precision-Recall Curves (Imbalanced Target)")
    axes[1].legend(fontsize=7)

    cm = confusion_matrix(y_test, (best_prob >= best_thr).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[2],
                xticklabels=["Pred Active", "Pred Churn"], yticklabels=["Actual Active", "Actual Churn"])
    axes[2].set_title(f"Confusion Matrix: {best_name}\n(threshold={best_thr:.2f})")
    plt.tight_layout()
    fig1_path = OUT / "stage4_churn_evaluation.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # 2. Global Permutation Importance (Top 15)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    top15 = feat_imp_df.head(15).sort_values("importance_mean")
    ax.barh(top15["feature"], top15["importance_mean"], xerr=top15["importance_std"], color="#2E7D32", alpha=0.88)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title(f"Global Feature Importance (Permutation ROC-AUC Drop) — {best_name}")
    ax.set_xlabel("Mean Decrease in ROC-AUC when Permuted")
    plt.tight_layout()
    fig2_path = OUT / "stage4_feature_importance.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    summary = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "feature_count": len(ALL_FEATURES),
        "naive_majority_baseline": naive_metrics,
        "models_at_0_50_threshold": results,
        "selected_model": best_name,
        "selected_model_tuned_threshold": best_tuned_metrics,
        "top_10_global_features": feat_imp_df.head(10).round(4).to_dict(orient="records"),
        "high_ltv_at_risk_count_in_test": int(len(high_ltv_df)),
        "top_5_high_ltv_at_risk": top_risk_export.head(5).to_dict(orient="records"),
        "charts": [str(fig1_path.relative_to(ROOT)), str(fig2_path.relative_to(ROOT))],
    }
    (OUT / "stage4_churn_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Stage 4: Churn Prediction & Explainability Complete ===")
    print(f"Train: {len(X_train):,} rows (churn={y_train.mean():.2%}) | Test: {len(X_test):,} rows (churn={y_test.mean():.2%})")
    print(f"Naive baseline (always 0): Acc={naive_metrics['accuracy']:.4f}, Recall={naive_metrics['recall']:.4f}, F1={naive_metrics['f1']:.4f}, ROC-AUC={naive_metrics['roc_auc']:.4f}")
    print("\nModel Comparison (threshold=0.50):")
    for name, m in results.items():
        print(f"  {name:30s} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f} LogLoss={m['log_loss']:.4f}")
    print(f"\nSelected Model: {best_name} | Tuned threshold={best_thr:.2f} -> F1={best_tuned_metrics['f1']:.4f}, Prec={best_tuned_metrics['precision']:.4f}, Rec={best_tuned_metrics['recall']:.4f}, CM={best_tuned_metrics['confusion_matrix']}")
    print("\nTop 10 Global Features (Permutation ROC-AUC):")
    print(feat_imp_df.head(10).round(4).to_string(index=False))
    print("\nTop 5 High-LTV (>= $1,000) At-Risk Customers (Test Split):")
    print(top_risk_export[["customer_id", "cust_tier_cd", "net_lifetime_spend_usd", "churn_probability", "churned", "top_3_drivers"]].head(5).to_string(index=False))
    return summary


if __name__ == "__main__":
    run_churn_modeling()
