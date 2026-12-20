# Stage 4: Customer Churn Prediction & Explainability Report

> **100% local (\$0)** scikit-learn reproduction of [`sql/02_bqml_churn_model.sql`](../../../sql/02_bqml_churn_model.sql). Original SQL files and Stage 1–3 outputs remain completely untouched.

---

## 1. Original BigQuery ML Workflow vs. Local Mirror

`sql/02_bqml_churn_model.sql` builds a `BOOSTED_TREE_CLASSIFIER` (`churn_boosted_tree_v1`) directly inside BigQuery:
- **Target:** `churned` (binary: 0 = active, 1 = churned; 19.3% positive rate).
- **Features:** 22 columns from `v_customer_churn_features` (5 categorical + 17 numeric; excludes `customer_id`, `last_campaign_id`, and `churned`).
- **Imbalance & split:** `AUTO_CLASS_WEIGHTS = TRUE`, `DATA_SPLIT_METHOD = 'RANDOM'`, `DATA_SPLIT_EVAL_FRACTION = 0.2`.
- **Explainability:** `ENABLE_GLOBAL_EXPLAIN = TRUE` + `ML.GLOBAL_EXPLAIN` + `ML.EXPLAIN_PREDICT` (top 3 features for customers with `net_lifetime_spend_usd >= 1000`).

| BigQuery ML Component | Local scikit-learn Equivalent (`train_churn_model.py`) |
|---|---|
| `CREATE MODEL ... BOOSTED_TREE_CLASSIFIER` | Benchmarked 4 classifiers (`LogisticRegression`, `RandomForest`, `GradientBoosting`, `HistGradientBoosting`) + `DummyClassifier` baseline |
| `AUTO_CLASS_WEIGHTS = TRUE` | `class_weight="balanced"` (or fold-isolated `compute_sample_weight("balanced")`) |
| Automatic preprocessing inside BQML | `ColumnTransformer` + `Pipeline` (`SimpleImputer` + `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")`) |
| `ML.EVALUATE` | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log Loss, Confusion Matrix, `classification_report` |
| `ML.GLOBAL_EXPLAIN` | Permutation Importance (`n_repeats=15`, `scoring="roc_auc"`) on held-out test set |
| `ML.EXPLAIN_PREDICT` | Single-feature median/mode baseline masking (`P(x) - P(x_masked)`); SHAP is not installed locally |

---

## 2. Data Leakage & Timestamp Audit (Mandatory Check)

Verified directly from `data/generated/auraretail.db` (read-only):
- `customers.signup_date` max: `2026-09-01`
- `orders.order_date` max: `2026-10-30` (0 negative `recency_days`)
- `support_tickets.created_date` max: `2026-10-29`
- `web_events.event_timestamp` max: `2026-10-31T23:59:12`
- `churned`: 0 NULLs; snapshot binary label evaluated at `anchor_date = 2026-10-31` (no `churn_date` column exists).

| Feature Group | Included in BQML Mirror? | Timing / Leakage Assessment |
|---|---|---|
| `customer_id` | **Excluded** | Pure identifier; would memorize IDs instead of generalizing. |
| `churned` | **Target only** | Never enters `X`. |
| `last_campaign_id` | **Excluded** | Excluded in `sql/02_bqml_churn_model.sql`. |
| `region`, `age_band`, `cust_tier_cd`, `primary_channel`, `chnl_src_id`, `tenure_days`, `email_opt_in` | Included | Static / pre-anchor profile features; safe. |
| `total_orders`, `adjusted_orders`, `return_rate`, `net_lifetime_spend_usd`, `avg_order_value_usd`, `distinct_categories` | Included | Historical 365-day aggregates ending `2026-10-30`. Safe for snapshot, though in production use a strict prediction cutoff date (`T - 30d`). |
| `total_tickets`, `escalated_tickets`, `avg_resolution_hours`, `avg_csat_score` | Included (flagged) | End `2026-10-29`. Safe for snapshot; *however*, in production ensure ticket resolution/CSAT occurred **before** cutoff `T` (tickets resolved *during* cancellation are leakage!). |
| `recency_days`, `web_events_90d`, `add_to_cart_90d`, `checkout_starts_90d`, `avg_session_sec_90d` | Included in full mirror; **dropped in ablation** | **Highest temporal-ambiguity risk:** `web_events` extends to `2026-10-31T23:59:12` (same day as anchor), and inactivity (`recency_days`) directly co-moves with churn in a snapshot label. |

### Leakage-Conservative Ablation Check (17 Features)
Dropping `recency_days` and all 4 `web_*_90d` columns (`LogisticRegression_Balanced` @ threshold `0.50`, held-out test):
- **Full 22-feature mirror:** ROC-AUC = **0.8747**, PR-AUC = **0.7280**, F1 = **0.6356**
- **Conservative 17-feature ablation:** ROC-AUC = **0.8198**, PR-AUC = **0.5950**, F1 = **0.5280** (Recall = **0.7824**, Precision = **0.3984**)
- *Interpretation:* Even without snapshot recency or 90-day web counts, order history, returns, and support friction carry strong predictive signal (`0.8198` ROC-AUC).

---

## 3. Model Comparison (5-Fold CV & Held-Out Test)

**Split protocol:** Stratified **80/20** (`4,000` train / `1,000` held-out test, **19.30%** churn in both, `random_state=42`). All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fit **inside each CV fold** via `Pipeline + ColumnTransformer`. Model selection and threshold tuning used **only** 5-fold CV out-of-fold probabilities on the training set.

### 5-Fold Cross-Validation on Training Set (threshold = `0.50`)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `Dummy_MostFrequent_Baseline` | 0.5000 | 0.1930 | 0.0000 | 0.0000 | 0.0000 | 0.8070 |
| **`LogisticRegression_Balanced`** ⭐ | **0.8996** | **0.7427** | 0.5355 | **0.8199** | 0.6479 | 0.8280 |
| `HistGradientBoosting_Balanced` | 0.8938 | 0.7213 | **0.5743** | 0.7863 | **0.6638** | **0.8462** |
| `RandomForest_Balanced` | 0.8920 | 0.7071 | 0.5545 | 0.7902 | 0.6517 | 0.8370 |
| `GradientBoosting_Weighted` | 0.8902 | 0.7003 | 0.5542 | 0.7953 | 0.6532 | 0.8370 |

### Held-Out Test Set (Untouched — threshold = `0.50`)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `Dummy_MostFrequent_Baseline` | 0.5000 | 0.1930 | 0.0000 | 0.0000 | 0.0000 | 0.8070 |
| **`LogisticRegression_Balanced`** ⭐ | **0.8747** | **0.7280** | 0.5376 | **0.7772** | 0.6356 | 0.8280 |
| `HistGradientBoosting_Balanced` | 0.8685 | 0.7050 | **0.5680** | 0.7358 | 0.6411 | **0.8410** |
| `GradientBoosting_Weighted` | 0.8678 | 0.6871 | 0.5543 | 0.7668 | 0.6435 | 0.8360 |
| `RandomForest_Balanced` | 0.8670 | 0.7087 | 0.5495 | **0.7772** | **0.6438** | 0.8340 |

*Why Logistic Regression won on ROC-AUC/PR-AUC:* The synthetic churn probability is generated from an additive logistic sigmoid formula, so a well-regularized linear model slightly outperforms tree ensembles here. Always benchmark a strong linear baseline!

---

## 4. Decision Threshold Tuning (CV OOF Only — Zero Test Leakage!)

Evaluating thresholds `0.15` → `0.85` on 5-fold CV out-of-fold probabilities selected **`0.67`** (CV F1 = **0.6844**, Precision = **0.6541**, Recall = **0.7176**).

### Final Held-Out Test Evaluation at CV-Tuned Threshold (`0.67`)
- **Accuracy:** `0.8740` (vs. `0.8070` dummy baseline)
- **Precision (Churned):** `0.6544`
- **Recall (Churned):** `0.7358`
- **F1-Score (Churned):** `0.6927` *(up from `0.6356` at `0.50`!)*
- **ROC-AUC:** `0.8747` | **PR-AUC:** `0.7280` | **Log Loss:** `0.4045`
- **Confusion Matrix:** `TN = 732`, `FP = 75`, `FN = 51`, `TP = 142`

```text
              precision    recall  f1-score   support
  Active (0)     0.9349    0.9071    0.9208       807
 Churned (1)     0.6544    0.7358    0.6927       193
    accuracy                         0.8740      1000
   macro avg     0.7946    0.8214    0.8067      1000
weighted avg     0.8807    0.8740    0.8767      1000
```

### Business Trade-Off of Errors
- **False Positive (`FP = 75`):** Customer would have stayed active, but we flagged them and sent a retention offer/outreach. *Cost:* minor outreach/discount cost (avoid giving large discounts unnecessarily).
- **False Negative (`FN = 51`):** Customer actually churns, but the model missed them. *Cost:* lost lifetime value (avg LTV = \$1,064+ overall, \$1,695 for VIPs) — usually **much more expensive** than a single retention email/call.
- Lowering the threshold catches more churners (higher Recall) at the cost of more False Positives; raising it focuses outreach only on the highest-certainty accounts (higher Precision).

---

## 5. Model Explainability (Global & Individual)

*(Note: `shap` is not installed locally, so no extra package was installed. We used permutation importance globally and single-feature median/mode baseline masking locally. **Important:** Model attributions measure **predictive sensitivity inside the fitted model**, **not** proven causal effects — e.g., sending an email won't magically erase a customer's ticket history!)*

### Top 10 Global Features (Held-Out Test Permutation ROC-AUC Drop)
| Rank | Feature | Mean ROC-AUC Drop | Std |
|---:|---|---:|---:|
| 1 | `recency_days` | **0.1843** | 0.0136 |
| 2 | `net_lifetime_spend_usd` | 0.0176 | 0.0062 |
| 3 | `escalated_tickets` | 0.0168 | 0.0025 |
| 4 | `web_events_90d` | 0.0067 | 0.0032 |
| 5 | `total_tickets` | 0.0066 | 0.0017 |
| 6 | `avg_order_value_usd` | 0.0014 | 0.0008 |
| 7 | `return_rate` | 0.0009 | 0.0030 |
| 8 | `avg_session_sec_90d` | 0.0006 | 0.0010 |
| 9 | `email_opt_in` | 0.0005 | 0.0001 |
| 10 | `total_orders` | 0.0005 | 0.0003 |

---

## 6. High-LTV At-Risk Customers (Held-Out Test Split, `net_lifetime_spend_usd >= $1,000`)

Out of **341 high-LTV customers** in the held-out test set: **318 Low**, **18 Medium**, **0 High**, **5 Critical** (**\$5,693.26** in historical spend inside the Critical bucket). No unnecessary demographic/PII columns (`age_band`, etc.) were exported.

| customer_id | LTV (USD) | Churn Prob | Risk Category | Pred | Actual | Top 3 Model Drivers (Non-Causal) |
|---|---:|---:|---|---:|---:|---|
| `CUST-000244` | \$1,068.78 | 0.9864 | Critical | 1 | 1 | `escalated_tickets=3.0 (+0.114)`; `total_tickets=4.0 (+0.026)`; `avg_csat_score=1.0 (+0.015)` |
| `CUST-004992` | \$1,040.73 | 0.9735 | Critical | 1 | 1 | `escalated_tickets=2.0 (+0.089)`; `recency_days=163.0 (+0.089)`; `total_tickets=3.0 (+0.032)` |
| `CUST-000004` | \$1,185.39 | 0.8058 | Critical | 1 | 0 | `recency_days=166.0 (+0.354)`; `web_events_90d=1.0 (+0.116)`; `adjusted_orders=2.0 (+0.108)` |
| `CUST-003101` | \$1,047.79 | 0.7701 | Critical | 1 | 0 | `total_tickets=5.0 (+0.310)`; `recency_days=148.0 (+0.301)`; `adjusted_orders=1.0 (+0.056)` |
| `CUST-001556` | \$1,350.57 | 0.7537 | Critical | 1 | 1 | `escalated_tickets=2.0 (+0.365)`; `total_tickets=2.0 (+0.115)`; `avg_csat_score=2.0 (+0.094)` |

*(Full top-30 high-LTV queue saved in `high_risk_customers.csv`.)*

---

## 7. Saved Artifacts & Reproduction

All Stage 4 outputs live inside `local/outputs/churn/`:
- `train_churn_model.py`, `churn_model_pipeline.joblib`, `churn_metrics.json`
- `confusion_matrix.csv`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`
- `threshold_comparison.csv`, `threshold_comparison.png`
- `feature_importance.csv`, `feature_importance.png`
- `high_risk_customers.csv`, `CHURN_MODEL_REPORT.md`

```powershell
cd project-01-data-science-agent
python local/outputs/churn/train_churn_model.py
```

### Limitations
1. Snapshot synthetic dataset — no true future `churn_date` window exists, so temporal robustness is checked via ablation rather than rolling-origin forward labels.
2. Local occlusion explanations approximate feature sensitivity rather than exact Shapley/TreeSHAP values.
3. Cloud-only BigQuery ML (`CREATE MODEL ... BOOSTED_TREE_CLASSIFIER`) was not executed (\$0 local mode).
