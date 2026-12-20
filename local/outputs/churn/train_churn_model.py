#!/usr/bin/env python3
"""Stage 4: Leak-Safe Customer Churn Prediction & Explainability Pipeline.

100% local ($0) reproduction of sql/02_bqml_churn_model.sql using SQLite (read-only),
scikit-learn Pipeline + ColumnTransformer, cross-validated threshold tuning (NO test-set
tuning!), global permutation importance, local single-feature masking attributions, and
a leakage-conservative sensitivity check (ablation without recency_days / web_events_90d).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent.parent
DB_PATH = ROOT / "data" / "generated" / "auraretail.db"

# Exact 22 feature columns from sql/02_bqml_churn_model.sql (customer_id & churned excluded!)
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

# Features flagged as high temporal-ambiguity / snapshot-window risk for ablation
CONSERVATIVE_DROP = {"recency_days", "web_events_90d", "add_to_cart_90d", "checkout_starts_90d", "avg_session_sec_90d"}
CONSERVATIVE_NUM = [c for c in NUMERIC_COLS if c not in CONSERVATIVE_DROP]
CONSERVATIVE_FEATURES = CATEGORICAL_COLS + CONSERVATIVE_NUM


def build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def calc_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def risk_bucket(prob: float, tuned_thr: float) -> str:
    if prob >= max(0.75, tuned_thr):
        return "Critical"
    if prob >= tuned_thr:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


def local_mask_explanations(
    model: Pipeline,
    X_train_ref: pd.DataFrame,
    X_targets: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    top_k: int = 3,
) -> list[list[dict]]:
    """Model-agnostic local explanations via single-feature median/mode masking.

    attribution = P(customer) - P(customer with feature f set to train baseline).
    Positive attribution => this customer's actual value pushes churn risk UP.
    NOTE: Reflects model sensitivity, NOT causal effect.
    """
    baseline = {}
    for c in num_cols:
        baseline[c] = float(X_train_ref[c].median())
    for c in cat_cols:
        baseline[c] = str(X_train_ref[c].mode().iloc[0])

    base_p = model.predict_proba(X_targets)[:, 1]
    feature_cols = cat_cols + num_cols
    deltas = {}
    for c in feature_cols:
        Xm = X_targets.copy()
        Xm[c] = baseline[c]
        deltas[c] = base_p - model.predict_proba(Xm)[:, 1]

    out = []
    for i in range(len(X_targets)):
        pairs = [(c, float(deltas[c][i])) for c in feature_cols]
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        out.append([
            {
                "feature": c,
                "value": round(float(X_targets.iloc[i][c]), 3) if c in num_cols else str(X_targets.iloc[i][c]),
                "attribution": round(v, 4),
            }
            for c, v in pairs[:top_k]
        ])
    return out


def make_candidates(cat_cols: list[str], num_cols: list[str]) -> dict[str, tuple[Pipeline, bool]]:
    """Return {name: (pipeline, needs_sample_weight)}."""
    return {
        "Dummy_MostFrequent_Baseline": (
            Pipeline([
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]),
            False,
        ),
        "LogisticRegression_Balanced": (
            Pipeline([
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
            False,
        ),
        "RandomForest_Balanced": (
            Pipeline([
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", RandomForestClassifier(
                    n_estimators=250, max_depth=8, min_samples_leaf=10,
                    class_weight="balanced", random_state=42, n_jobs=-1,
                )),
            ]),
            False,
        ),
        "GradientBoosting_Weighted": (
            Pipeline([
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", GradientBoostingClassifier(
                    n_estimators=60, max_depth=4, learning_rate=0.08,
                    subsample=0.85, random_state=42,
                )),
            ]),
            True,
        ),
        "HistGradientBoosting_Balanced": (
            Pipeline([
                ("prep", build_preprocessor(cat_cols, num_cols)),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=80, max_depth=5, learning_rate=0.08,
                    class_weight="balanced", random_state=42,
                )),
            ]),
            False,
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Read-only load from SQLite analytics view
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
        ts_audit = {
            "orders_max_date": conn.execute("SELECT MAX(order_date) FROM orders").fetchone()[0],
            "tickets_max_date": conn.execute("SELECT MAX(created_date) FROM support_tickets").fetchone()[0],
            "web_events_max_ts": conn.execute("SELECT MAX(event_timestamp) FROM web_events").fetchone()[0],
            "customers_max_signup": conn.execute("SELECT MAX(signup_date) FROM customers").fetchone()[0],
        }
    finally:
        conn.close()

    # Validate inputs strictly
    assert len(df) == 5000, f"Expected 5000 rows, got {len(df)}"
    assert df["customer_id"].nunique() == 5000, "Duplicate customer_id found!"
    assert df[TARGET_COL].isna().sum() == 0, "Null values in target!"
    assert "customer_id" not in ALL_FEATURES and TARGET_COL not in ALL_FEATURES
    assert set(ALL_FEATURES).issubset(set(df.columns)), "Missing expected BQML feature columns!"

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).to_numpy()
    indices = np.arange(len(df))

    # 2. Strict stratified 80/20 Train / Held-Out Test split
    #    Model selection & threshold tuning happen EXCLUSIVELY on 5-fold CV inside Train!
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=0.20, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 3. 5-fold CV on Training set (unbiased model comparison + OOF probabilities for threshold tuning)
    candidates = make_candidates(CATEGORICAL_COLS, NUMERIC_COLS)
    cv_results = {}
    oof_probs = {}
    for name, (pipe, needs_sw) in candidates.items():
        if needs_sw:
            # Manual CV loop so sample_weight applies only to fold training rows (zero leakage)
            oof = np.zeros(len(y_train), dtype=float)
            for tr_i, va_i in cv.split(X_train, y_train):
                sw = compute_sample_weight(class_weight="balanced", y=y_train[tr_i])
                pipe.fit(X_train.iloc[tr_i], y_train[tr_i], clf__sample_weight=sw)
                oof[va_i] = pipe.predict_proba(X_train.iloc[va_i])[:, 1]
        else:
            oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        oof_probs[name] = oof
        cv_results[name] = calc_metrics(y_train, oof, threshold=0.50)

    # Select best non-dummy model by 5-fold CV ROC-AUC (tie-break: PR-AUC)
    model_names = [n for n in cv_results if n != "Dummy_MostFrequent_Baseline"]
    best_name = max(model_names, key=lambda n: (cv_results[n]["roc_auc"], cv_results[n]["pr_auc"]))

    # 4. Tune decision threshold using ONLY Training 5-fold OOF probabilities (NOT test set!)
    oof_best = oof_probs[best_name]
    thresholds = np.round(np.arange(0.15, 0.86, 0.02), 2)
    thr_rows = []
    for thr in thresholds:
        yp = (oof_best >= thr).astype(int)
        cm = confusion_matrix(y_train, yp)
        tn, fp, fn, tp = cm.ravel()
        thr_rows.append({
            "threshold": float(thr),
            "cv_precision": round(float(precision_score(y_train, yp, zero_division=0)), 4),
            "cv_recall": round(float(recall_score(y_train, yp, zero_division=0)), 4),
            "cv_f1": round(float(f1_score(y_train, yp, zero_division=0)), 4),
            "cv_fp_unnecessary_contacts": int(fp),
            "cv_fn_missed_churners": int(fn),
            "cv_tp_caught_churners": int(tp),
            "cv_tn_correct_active": int(tn),
        })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(OUT / "threshold_comparison.csv", index=False)

    best_thr_row = thr_df.sort_values(["cv_f1", "cv_recall"], ascending=False).iloc[0]
    chosen_threshold = float(best_thr_row["threshold"])

    # 5. Refit ALL candidate models on full 80% Training set & evaluate ONCE on untouched 20% Test set
    fitted = {}
    test_probs = {}
    test_results_050 = {}
    for name, (pipe, needs_sw) in candidates.items():
        if needs_sw:
            sw = compute_sample_weight(class_weight="balanced", y=y_train)
            pipe.fit(X_train, y_train, clf__sample_weight=sw)
        else:
            pipe.fit(X_train, y_train)
        fitted[name] = pipe
        tp_vec = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = tp_vec
        test_results_050[name] = calc_metrics(y_test, tp_vec, threshold=0.50)

    best_model = fitted[best_name]
    best_test_prob = test_probs[best_name]
    assert np.all((best_test_prob >= 0.0) & (best_test_prob <= 1.0)), "Invalid probabilities!"
    best_test_tuned = calc_metrics(y_test, best_test_prob, threshold=chosen_threshold)
    best_test_pred = (best_test_prob >= chosen_threshold).astype(int)
    cls_report_text = classification_report(
        y_test, best_test_pred, target_names=["Active (0)", "Churned (1)"], digits=4
    )
    cls_report_dict = classification_report(
        y_test, best_test_pred, target_names=["Active (0)", "Churned (1)"], output_dict=True
    )

    # Save confusion matrix CSV (held-out test, CV-tuned threshold)
    cm_arr = confusion_matrix(y_test, best_test_pred)
    cm_df = pd.DataFrame(
        cm_arr,
        index=["Actual_Active_0", "Actual_Churned_1"],
        columns=["Predicted_Active_0", "Predicted_Churned_1"],
    )
    cm_df.to_csv(OUT / "confusion_matrix.csv")

    # Save trained pipeline artifact
    model_path = OUT / "churn_model_pipeline.joblib"
    joblib.dump(best_model, model_path)

    # 6. Leakage-conservative sensitivity check (ablation dropping snapshot-window recency/90d web features)
    cons_pipe = Pipeline([
        ("prep", build_preprocessor(CATEGORICAL_COLS, CONSERVATIVE_NUM)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    cons_pipe.fit(X_train[CONSERVATIVE_FEATURES], y_train)
    cons_prob = cons_pipe.predict_proba(X_test[CONSERVATIVE_FEATURES])[:, 1]
    cons_metrics = calc_metrics(y_test, cons_prob, threshold=0.50)

    # 7. Global Permutation Importance on held-out Test set (raw input features)
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=15, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    feat_imp_df = (
        pd.DataFrame({
            "feature": ALL_FEATURES,
            "importance_mean_roc_auc_drop": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values("importance_mean_roc_auc_drop", ascending=False)
        .reset_index(drop=True)
    )
    feat_imp_df.to_csv(OUT / "feature_importance.csv", index=False)

    # 8. Individual explanations & High-LTV customer risk analysis (no unnecessary PII like age_band!)
    test_meta = df.iloc[idx_test].copy().reset_index(drop=True)
    test_meta["churn_probability"] = best_test_prob
    test_meta["predicted_churned"] = best_test_pred
    test_meta["risk_category"] = [risk_bucket(float(p), chosen_threshold) for p in best_test_prob]

    high_ltv_all = test_meta[test_meta["net_lifetime_spend_usd"] >= 1000.0].copy()
    high_ltv_top = high_ltv_all.sort_values("churn_probability", ascending=False).head(30).copy()
    top_indices_in_test = high_ltv_top.index.to_numpy()
    local_exps = local_mask_explanations(
        best_model, X_train, X_test.iloc[top_indices_in_test], CATEGORICAL_COLS, NUMERIC_COLS, top_k=3
    )
    high_ltv_top["top_3_model_drivers"] = [
        "; ".join(f"{e['feature']}={e['value']} ({e['attribution']:+.3f})" for e in ex)
        for ex in local_exps
    ]
    export_cols = [
        "customer_id",
        "net_lifetime_spend_usd",
        "churn_probability",
        "risk_category",
        "predicted_churned",
        "churned",
        "top_3_model_drivers",
    ]
    high_risk_export = high_ltv_top[export_cols].copy()
    high_risk_export["churn_probability"] = high_risk_export["churn_probability"].round(4)
    high_risk_export.to_csv(OUT / "high_risk_customers.csv", index=False)

    risk_dist_high_ltv = high_ltv_all["risk_category"].value_counts().to_dict()
    revenue_at_high_critical_risk = round(
        float(high_ltv_all.loc[high_ltv_all["risk_category"].isin(["High", "Critical"]), "net_lifetime_spend_usd"].sum()),
        2,
    )

    # ------------------------------------------------------------------
    # PLOTS (saved individually as requested)
    # ------------------------------------------------------------------
    # 1. confusion_matrix.png
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Pred Active (0)", "Pred Churn (1)"],
        yticklabels=["Actual Active (0)", "Actual Churn (1)"],
        annot_kws={"size": 12},
    )
    ax.set_title(f"Held-Out Test Confusion Matrix\n{best_name} (CV-tuned threshold = {chosen_threshold:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. roc_curve.png
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name, tp_vec in test_probs.items():
        RocCurveDisplay.from_predictions(y_test, tp_vec, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("Held-Out Test ROC Curves — Model Comparison")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. precision_recall_curve.png
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name, tp_vec in test_probs.items():
        if name == "Dummy_MostFrequent_Baseline":
            continue
        PrecisionRecallDisplay.from_predictions(y_test, tp_vec, name=name, ax=ax)
    ax.axhline(y_test.mean(), color="k", linestyle="--", linewidth=0.9, label=f"No-skill baseline ({y_test.mean():.3f})")
    ax.set_title("Held-Out Test Precision-Recall Curves (19.3% Churn)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # 4. threshold_comparison.png
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(thr_df["threshold"], thr_df["cv_precision"], label="Precision (CV OOF)", linewidth=2, color="#1E88E5")
    ax.plot(thr_df["threshold"], thr_df["cv_recall"], label="Recall (CV OOF)", linewidth=2, color="#E53935")
    ax.plot(thr_df["threshold"], thr_df["cv_f1"], label="F1-Score (CV OOF)", linewidth=2.2, color="#2E7D32")
    ax.axvline(chosen_threshold, color="#2E7D32", linestyle="--", label=f"Selected Threshold = {chosen_threshold:.2f}")
    ax.axvline(0.50, color="#757575", linestyle=":", label="Default = 0.50")
    ax.set_title(f"Decision Threshold Tuning on 5-Fold CV OOF ({best_name})\n(Test Set Kept Completely Untouched)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "threshold_comparison.png", dpi=150)
    plt.close(fig)

    # 5. feature_importance.png
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    top15 = feat_imp_df.head(15).sort_values("importance_mean_roc_auc_drop")
    ax.barh(top15["feature"], top15["importance_mean_roc_auc_drop"], xerr=top15["importance_std"], color="#2E7D32", alpha=0.88)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title(f"Permutation Feature Importance (Held-Out Test ROC-AUC Drop)\n{best_name}")
    ax.set_xlabel("Mean Decrease in ROC-AUC When Shuffled")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Save complete metrics JSON
    # ------------------------------------------------------------------
    metrics_payload = {
        "split_protocol": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "held_out_test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "cv_folds_on_train": 5,
            "random_state": 42,
            "threshold_tuned_on": "5-fold StratifiedKFold OOF probabilities (Training set only)",
            "shap_installed": False,
            "explanation_method": "Permutation importance (global) + single-feature median/mode masking (local)",
        },
        "timestamp_leakage_audit": ts_audit,
        "features_used_full_bqml_mirror": ALL_FEATURES,
        "features_excluded_from_model": ["customer_id", "last_campaign_id", "churned"],
        "cv_5fold_results_threshold_0_50": cv_results,
        "held_out_test_results_threshold_0_50": test_results_050,
        "selected_model": best_name,
        "cv_tuned_threshold": chosen_threshold,
        "cv_best_threshold_row": best_thr_row.to_dict(),
        "held_out_test_selected_model_tuned": best_test_tuned,
        "classification_report_test_tuned": cls_report_dict,
        "leakage_ablation_conservative_logreg_test_0_50": {
            "dropped_features": sorted(CONSERVATIVE_DROP),
            "remaining_feature_count": len(CONSERVATIVE_FEATURES),
            "metrics": cons_metrics,
        },
        "top_10_global_features": feat_imp_df.head(10).round(4).to_dict(orient="records"),
        "high_ltv_risk_summary_test_set": {
            "definition": "net_lifetime_spend_usd >= 1000.0 (held-out test split)",
            "high_ltv_customers_in_test": int(len(high_ltv_all)),
            "risk_category_counts": risk_dist_high_ltv,
            "revenue_in_high_or_critical_risk_usd": revenue_at_high_critical_risk,
            "top_5_exported": high_risk_export.head(5).to_dict(orient="records"),
        },
    }
    (OUT / "churn_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Print verified summary
    print("=== Stage 4: Leak-Safe Churn Prediction & Explainability Complete ===")
    print(f"Train: {len(X_train):,} ({y_train.mean():.2%}) | Held-Out Test: {len(X_test):,} ({y_test.mean():.2%})")
    print("Timestamp audit:", ts_audit)
    print("\n--- 5-Fold CV Results on Training Set (threshold=0.50) ---")
    for n, m in cv_results.items():
        print(f"  {n:30s} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f} Acc={m['accuracy']:.4f}")
    print(f"\nSelected model (by CV ROC-AUC): {best_name}")
    print(f"CV-tuned optimal F1 threshold (NOT tuned on test!): {chosen_threshold:.2f} -> CV F1={best_thr_row['cv_f1']:.4f} (Prec={best_thr_row['cv_precision']:.4f}, Rec={best_thr_row['cv_recall']:.4f})")
    print("\n--- Held-Out Test Results (threshold=0.50) ---")
    for n, m in test_results_050.items():
        print(f"  {n:30s} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f} Acc={m['accuracy']:.4f}")
    print(f"\n--- Held-Out Test Results: {best_name} at CV-Tuned Threshold ({chosen_threshold:.2f}) ---")
    print(best_test_tuned)
    print("\nClassification Report (Held-Out Test):")
    print(cls_report_text)
    print("\n--- Leakage-Conservative Ablation (dropping recency_days + 4 web_90d cols, LogReg @ 0.50) ---")
    print(cons_metrics)
    print("\n--- Top 10 Global Features (Test Permutation ROC-AUC Drop) ---")
    print(feat_imp_df.head(10).round(4).to_string(index=False))
    print(f"\n--- High-LTV (>= $1,000) Risk Summary (Test Split: {len(high_ltv_all)} customers) ---")
    print("Counts:", risk_dist_high_ltv, f"| Revenue in High/Critical: ${revenue_at_high_critical_risk:,.2f}")
    print(high_risk_export.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
