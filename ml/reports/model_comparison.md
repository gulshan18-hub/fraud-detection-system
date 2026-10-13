# Model Comparison Report

Generated: 2026-09-23T20:20:51.611304+00:00  
XGBoost available: False | SMOTE source: in-house fallback (imbalanced-learn not installed)

| Model | Technique | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| gradient_boosting | class_weight | 0.096 | 0.727 | 0.170 | 0.819 | 0.208 |
| logistic_regression | smote | 0.085 | 0.759 | 0.153 | 0.811 | 0.169 |
| logistic_regression | class_weight | 0.082 | 0.761 | 0.148 | 0.812 | 0.169 |
| gradient_boosting | smote | 0.300 | 0.031 | 0.057 | 0.804 | 0.144 |
| random_forest | class_weight | 0.132 | 0.423 | 0.202 | 0.802 | 0.118 |
| random_forest | smote | 0.109 | 0.501 | 0.179 | 0.791 | 0.113 |

**Selected production model:** `gradient_boosting__class_weight`


## Why not select on accuracy alone
Fraud is a small minority of transactions here, so a model that predicts "legitimate" for everything would still score highly on accuracy while catching zero fraud. We rank by PR-AUC (precision-recall area under the curve), which stays meaningful under heavy class imbalance, and weight recall heavily: a missed fraudulent transaction (false negative) is typically far more costly than a false alarm on a legitimate one (false positive), which only costs a manual review step. The right operating point is a business decision, not a pure ML one — the risk thresholds in config.py (0.30 / 0.70) are deliberately separate from this model-selection step and can be retuned independently.


## Top global feature importances

- `categorical__transaction_type_DEBIT`: 0.0368 (source: permutation_importance)
- `categorical__transaction_type_CASH_IN`: 0.0192 (source: permutation_importance)
- `categorical__transaction_type_PAYMENT`: 0.0168 (source: permutation_importance)
- `numeric__amount`: 0.0168 (source: permutation_importance)
- `numeric__customer_avg_amount_30d`: 0.0148 (source: permutation_importance)
- `numeric__hour_of_day`: 0.0088 (source: permutation_importance)
- `numeric__is_foreign_transaction`: 0.0060 (source: permutation_importance)
- `numeric__account_age_days`: 0.0024 (source: permutation_importance)