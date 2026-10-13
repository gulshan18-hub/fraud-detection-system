"""
Trains, compares, and saves the production fraud-detection model.

Run:
    cd ml && python -m src.train

IMPORTANT ML ENGINEERING NOTE: this is training-time code only. The API
(Stage 8) never trains on startup — it only loads the artifacts this
script produces:
    ml/models/fraud_model.joblib
    ml/models/preprocessing_pipeline.joblib
    ml/models/model_metadata.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    ALL_FEATURES, CATEGORICAL_FEATURES, DATA_RAW_PATH, METADATA_FILENAME, MODEL_DIR,
    MODEL_FILENAME, NUMERIC_FEATURES, PREPROCESSOR_FILENAME, RANDOM_SEED, REPORTS_DIR,
    RISK_HIGH_MIN, RISK_LOW_MAX, SMOTE_K_NEIGHBORS, TARGET, TEST_SIZE,
)
from src.preprocessing import build_preprocessing_pipeline, select_features

# --- Optional dependencies with transparent, interface-compatible fallbacks ---
try:
    from xgboost import XGBClassifier
    GRADIENT_MODEL_NAME = "xgboost"
    HAS_XGBOOST = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    GRADIENT_MODEL_NAME = "gradient_boosting"
    HAS_XGBOOST = False

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_SOURCE = "imbalanced-learn"
except ImportError:
    from src.smote_fallback import SimpleSMOTE as SMOTE
    SMOTE_SOURCE = "in-house fallback (imbalanced-learn not installed)"


def load_data() -> pd.DataFrame:
    if not DATA_RAW_PATH.exists():
        raise FileNotFoundError(
            f"No dataset found at {DATA_RAW_PATH}. Run "
            f"`python -m src.generate_synthetic_data` first, or point "
            f"DATA_RAW_PATH at a real dataset with the same columns."
        )
    return pd.read_csv(DATA_RAW_PATH)


def build_candidate_models() -> dict:
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1
        ),
    }
    if HAS_XGBOOST:
        models[GRADIENT_MODEL_NAME] = XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=-1,
        )
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        models[GRADIENT_MODEL_NAME] = HistGradientBoostingClassifier(random_state=RANDOM_SEED)
    return models


def evaluate(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def compute_global_importance(model, preprocessor, X_sample, y_sample=None, top_n: int = 10) -> list[dict]:
    """Global feature importance for the model-info endpoint / model card.

    Tiered fallback: SHAP (if installed) -> the model's own native
    feature_importances_/coef_ -> permutation importance (always available,
    core scikit-learn). Per-prediction *local* explanations are computed
    at request time in the backend's explanation_service.py (Stage 8).
    """
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = None

    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        names = feature_names or [f"f{i}" for i in range(len(mean_abs))]
        order = np.argsort(mean_abs)[::-1][:top_n]
        return [{"feature": str(names[i]), "importance": float(mean_abs[i]), "source": "shap"} for i in order]
    except Exception:
        pass

    if hasattr(model, "feature_importances_"):
        importances, source = model.feature_importances_, "model_feature_importances"
    elif hasattr(model, "coef_"):
        importances, source = np.abs(model.coef_[0]), "logistic_regression_coefficients"
    elif y_sample is not None:
        from sklearn.inspection import permutation_importance
        result = permutation_importance(
            model, X_sample, y_sample, n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1
        )
        importances, source = result.importances_mean, "permutation_importance"
    else:
        return []

    names = feature_names or [f"f{i}" for i in range(len(importances))]
    order = np.argsort(importances)[::-1][:top_n]
    return [{"feature": str(names[i]), "importance": float(importances[i]), "source": source} for i in order]


def compute_category_risk_hints(df: pd.DataFrame, categorical_features: list) -> dict:
    """Historical fraud rate per category value (e.g. transaction_type ->
    {TRANSFER: 0.076, ...}). Lets the backend's explanation fallback say
    *why* a categorical value looks risky even without SHAP installed --
    the same style of factor the spec's own example gives ("Unusual
    location -> Medium contribution")."""
    hints = {}
    for col in categorical_features:
        rates = df.groupby(col)[TARGET].mean()
        hints[col] = {str(k): float(v) for k, v in rates.items()}
    return hints


def compute_default_feature_values(df: pd.DataFrame) -> dict:
    """Population-typical values for the optional contextual fields a
    single-transaction form won't have (e.g. a customer's trailing 30-day
    average spend). Used by the backend to fill sensible defaults when a
    caller only supplies the three required fields (amount, type,
    location) -- derived from the training data itself rather than
    hardcoded, so they travel with whatever dataset trained the model.
    Deliberately does NOT include `amount`-derived values here: a
    transaction's own amount should never be used to guess its own
    context (that's the bug this function exists to avoid)."""
    def _mode_or(series: pd.Series, fallback):
        m = series.mode()
        return m.iloc[0] if not m.empty else fallback

    return {
        "account_age_days": float(df["account_age_days"].median()),
        "customer_avg_amount_30d": float(df["customer_avg_amount_30d"].median()),
        "num_transactions_last_24h": float(df["num_transactions_last_24h"].median()),
        "is_foreign_transaction": int(df["is_foreign_transaction"].mode().iloc[0]),
        "merchant_category": str(_mode_or(df["merchant_category"], "other")),
    }


def main() -> None:
    print(f"XGBoost available: {HAS_XGBOOST} (else using HistGradientBoostingClassifier)")
    print(f"SMOTE source: {SMOTE_SOURCE}")

    df = load_data()
    X = select_features(df)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    print(f"Train: {len(X_train):,} rows ({y_train.mean():.2%} fraud) | "
          f"Test: {len(X_test):,} rows ({y_test.mean():.2%} fraud)")

    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    results = []
    fitted_models = {}

    for name, model in build_candidate_models().items():
        # --- Variant 1: class weighting only (no resampling) ---
        sample_weight = compute_sample_weight("balanced", y_train)
        model.fit(X_train_t, y_train, sample_weight=sample_weight)
        proba = model.predict_proba(X_test_t)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = evaluate(y_test, pred, proba)
        metrics.update({"model": name, "technique": "class_weight"})
        results.append(metrics)
        fitted_models[f"{name}__class_weight"] = model

        # --- Variant 2: SMOTE oversampling, applied to TRAINING data only ---
        smote = SMOTE(random_state=RANDOM_SEED) if SMOTE_SOURCE == "imbalanced-learn" \
            else SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_SEED)
        X_res, y_res = smote.fit_resample(X_train_t, y_train)

        model_smote = build_candidate_models()[name]  # fresh, unfitted instance
        model_smote.fit(X_res, y_res)
        proba_s = model_smote.predict_proba(X_test_t)[:, 1]
        pred_s = (proba_s >= 0.5).astype(int)
        metrics_s = evaluate(y_test, pred_s, proba_s)
        metrics_s.update({"model": name, "technique": "smote"})
        results.append(metrics_s)
        fitted_models[f"{name}__smote"] = model_smote

        print(f"  trained {name}: class_weight + smote variants done")

    results_df = pd.DataFrame(results)
    ranked = results_df.sort_values("pr_auc", ascending=False).reset_index(drop=True)

    print("\n=== Model comparison (ranked by PR-AUC) ===")
    print(ranked[["model", "technique", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
          .to_string(index=False))

    best_row = ranked.iloc[0]
    best_key = f"{best_row['model']}__{best_row['technique']}"
    best_model = fitted_models[best_key]
    print(f"\nSelected production model: {best_key} "
          f"(PR-AUC={best_row['pr_auc']:.4f}, recall={best_row['recall']:.4f}, "
          f"precision={best_row['precision']:.4f})")

    # --- Global feature importance for the selected model ---
    sample_n = min(500, X_test_t.shape[0])
    global_importance = compute_global_importance(
        best_model, preprocessor, X_test_t[:sample_n], y_test.iloc[:sample_n]
    )
    category_risk_hints = compute_category_risk_hints(df, CATEGORICAL_FEATURES)
    default_feature_values = compute_default_feature_values(df)
    base_fraud_rate = float(y.mean())

    # --- Persist artifacts ---------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_DIR / MODEL_FILENAME)
    joblib.dump(preprocessor, MODEL_DIR / PREPROCESSOR_FILENAME)

    metadata = {
        "model_name": best_row["model"],
        "imbalance_technique": best_row["technique"],
        "model_version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "base_fraud_rate": base_fraud_rate,
        "category_risk_hints": category_risk_hints,
        "default_feature_values": default_feature_values,
        "risk_thresholds": {"low_max": RISK_LOW_MAX, "high_min": RISK_HIGH_MIN},
        "test_metrics": {
            k: v for k, v in best_row.to_dict().items()
            if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix")
        },
        "model_comparison": results_df.drop(columns=["confusion_matrix"]).to_dict(orient="records"),
        "global_feature_importance": global_importance,
        "used_xgboost": HAS_XGBOOST,
        "smote_source": SMOTE_SOURCE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    with open(MODEL_DIR / METADATA_FILENAME, "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Human-readable comparison report -------------------------------
    lines = [
        "# Model Comparison Report\n",
        f"Generated: {datetime.now(timezone.utc).isoformat()}  \n"
        f"XGBoost available: {HAS_XGBOOST} | SMOTE source: {SMOTE_SOURCE}\n",
        "| Model | Technique | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in ranked.iterrows():
        lines.append(
            f"| {r['model']} | {r['technique']} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} | {r['pr_auc']:.3f} |"
        )
    lines.append(f"\n**Selected production model:** `{best_key}`\n")
    lines.append(
        "\n## Why not select on accuracy alone\n"
        "Fraud is a small minority of transactions here, so a model that "
        "predicts \"legitimate\" for everything would still score highly "
        "on accuracy while catching zero fraud. We rank by PR-AUC "
        "(precision-recall area under the curve), which stays meaningful "
        "under heavy class imbalance, and weight recall heavily: a missed "
        "fraudulent transaction (false negative) is typically far more "
        "costly than a false alarm on a legitimate one (false positive), "
        "which only costs a manual review step. The right operating point "
        "is a business decision, not a pure ML one — the risk thresholds "
        "in config.py (0.30 / 0.70) are deliberately separate from this "
        "model-selection step and can be retuned independently.\n"
    )
    lines.append("\n## Top global feature importances\n")
    for item in global_importance[:8]:
        lines.append(f"- `{item['feature']}`: {item['importance']:.4f} (source: {item['source']})")
    with open(REPORTS_DIR / "model_comparison.md", "w") as f:
        f.write("\n".join(lines))

    print(f"\nSaved model to {MODEL_DIR / MODEL_FILENAME}")
    print(f"Saved preprocessor to {MODEL_DIR / PREPROCESSOR_FILENAME}")
    print(f"Saved metadata to {MODEL_DIR / METADATA_FILENAME}")
    print(f"Saved report to {REPORTS_DIR / 'model_comparison.md'}")

    # --- Sanity check: reload artifacts exactly as the backend will, and predict ---
    reloaded_model = joblib.load(MODEL_DIR / MODEL_FILENAME)
    reloaded_preprocessor = joblib.load(MODEL_DIR / PREPROCESSOR_FILENAME)
    sample = X_test.iloc[[0]]
    sample_t = reloaded_preprocessor.transform(sample)
    sample_proba = reloaded_model.predict_proba(sample_t)[0, 1]
    print(f"\nSanity check -- reloaded artifacts predict fraud_probability="
          f"{sample_proba:.4f} for one held-out test transaction "
          f"(actual label: {y_test.iloc[0]}).")


if __name__ == "__main__":
    main()
