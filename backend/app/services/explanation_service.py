"""
Per-prediction (local) explanation: which features most influenced *this*
specific prediction. Tries SHAP first (if installed); falls back to a
transparent heuristic that combines:
  - for numeric features, how many standard deviations the value sits
    from the mean the preprocessing pipeline's scaler was fit on
  - for categorical features, how the category's historical fraud rate
    (baked into model_metadata.json by ml/src/train.py) compares to the
    overall base rate

Either path is presented as a model-based risk factor, never as proof of
fraud (see spec section 9) -- callers should keep that framing in any UI
copy built on top of this.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from app.ml.model_loader import LoadedModel


def explain_prediction(loaded: LoadedModel, features: dict, top_n: int = 5) -> list[dict]:
    try:
        return _explain_with_shap(loaded, features, top_n)
    except Exception:
        return _explain_with_heuristic(loaded, features, top_n)


# --- SHAP path (used automatically if `shap` is installed) -----------------

def _explain_with_shap(loaded: LoadedModel, features: dict, top_n: int) -> list[dict]:
    import shap  # local import: optional dependency

    row = pd.DataFrame([features]).reindex(columns=loaded.metadata["features"])
    transformed = loaded.preprocessor.transform(row)
    names = list(loaded.preprocessor.get_feature_names_out())

    explainer = shap.TreeExplainer(loaded.model)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):  # some SHAP versions return [class0, class1]
        shap_values = shap_values[1]
    values = np.asarray(shap_values)[0]

    order = np.argsort(np.abs(values))[::-1][:top_n]
    magnitudes = [abs(values[i]) for i in order]
    max_mag = max(magnitudes) or 1.0
    results = []
    for i in order:
        results.append({
            "feature": _humanize(names[i]),
            "contribution": _level(abs(values[i]) / max_mag),
            "direction": "increases_risk" if values[i] > 0 else "decreases_risk",
            "detail": None,
            "source": "shap",
        })
    return results


# --- Heuristic fallback (used automatically if `shap` is not installed) ----

def _explain_with_heuristic(loaded: LoadedModel, features: dict, top_n: int) -> list[dict]:
    metadata = loaded.metadata
    numeric_features = metadata.get("numeric_features", [])
    categorical_features = metadata.get("categorical_features", [])
    category_hints = metadata.get("category_risk_hints", {})
    baseline_rate = metadata.get("base_fraud_rate") or 0.01

    scored = []

    scaler = _find_numeric_scaler(loaded.preprocessor)
    if scaler is not None:
        for i, name in enumerate(numeric_features):
            if name not in features:
                continue
            mean = scaler.mean_[i]
            std = scaler.scale_[i] or 1.0
            z = (float(features[name]) - mean) / std
            scored.append({
                "feature": _humanize(name),
                "magnitude": abs(z),
                "direction": "increases_risk" if z > 0 else "decreases_risk",
                "detail": f"{features[name]:g} is about {abs(z):.1f} standard deviations "
                          f"{'above' if z > 0 else 'below'} the typical value for this field.",
            })

    for name in categorical_features:
        value = features.get(name)
        rate = category_hints.get(name, {}).get(str(value))
        if value is None or rate is None or baseline_rate == 0:
            continue
        ratio = rate / baseline_rate
        scored.append({
            "feature": _humanize(name),
            "magnitude": abs(ratio - 1),
            "direction": "increases_risk" if ratio > 1 else "decreases_risk",
            "detail": f"'{value}' has a historical fraud rate of {rate:.1%}, "
                      f"vs {baseline_rate:.1%} overall.",
        })

    scored.sort(key=lambda item: item["magnitude"], reverse=True)
    top = scored[:top_n]
    max_mag = max((item["magnitude"] for item in top), default=1.0) or 1.0

    return [
        {
            "feature": item["feature"],
            "contribution": _level(item["magnitude"] / max_mag),
            "direction": item["direction"],
            "detail": item["detail"],
            "source": "heuristic (SHAP not installed; ranks by scaled deviation from typical + "
                      "historical category fraud rate)",
        }
        for item in top
    ]


def _find_numeric_scaler(preprocessor):
    """Dig the fitted StandardScaler out of the ColumnTransformer built by
    ml/src/preprocessing.py's build_preprocessing_pipeline(). Returns None
    if the preprocessor doesn't have the expected shape (defensive -- the
    heuristic just skips numeric z-scores in that case)."""
    try:
        for name, pipeline, _cols in preprocessor.transformers_:
            if name == "numeric":
                return pipeline.named_steps["scaler"]
    except Exception:
        return None
    return None


def _level(ratio: float) -> str:
    if ratio > 0.66:
        return "High"
    if ratio > 0.33:
        return "Medium"
    return "Low"


def _humanize(name: str) -> str:
    label = name.split("__")[-1]
    # one-hot columns look like "transaction_type_TRANSFER" -> keep readable
    return label.replace("_", " ").strip().capitalize()
