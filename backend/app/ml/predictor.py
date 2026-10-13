"""
Core inference: takes fully-resolved feature dict(s), runs them through the
saved preprocessing pipeline and model, and returns fraud probabilities.

Deliberately framework-agnostic (no FastAPI/Pydantic imports) so it can be
imported and tested directly.
"""
from __future__ import annotations

import pandas as pd

from app.ml.model_loader import LoadedModel


def predict_proba(loaded: LoadedModel, features: dict) -> float:
    """`features` must contain at least the raw columns the preprocessing
    pipeline expects (see loaded.metadata['features']); extra keys are
    ignored, since reindex below chooses exactly the columns the model was
    trained on, in the right order."""
    return predict_proba_batch(loaded, [features])[0]


def predict_proba_batch(loaded: LoadedModel, features_list: list[dict]) -> list[float]:
    """Vectorized form of predict_proba: transforms and scores every row in
    one call instead of one call per row.

    This matters more than it might look: profiled against the real
    trained model, one-row-at-a-time scoring costs ~5ms/row (mostly
    per-call Python/sklearn overhead, not the actual arithmetic), while
    scoring the same rows as one batch costs ~0.01ms/row -- roughly a
    500x difference. At this API's configured batch size ceiling
    (MAX_BATCH_ROWS, 50,000 by default) that's the difference between a
    handful of seconds and several minutes of a blocked HTTP request.
    predict_proba() above is defined in terms of this function (as a
    batch of one) specifically so the two can never silently drift apart.
    """
    if not features_list:
        return []
    frame = pd.DataFrame(features_list).reindex(columns=loaded.metadata["features"])
    if frame.isna().any(axis=None):
        bad_rows = frame.index[frame.isna().any(axis=1)].tolist()
        raise ValueError(f"Missing required feature value(s) in row(s): {bad_rows}")
    transformed = loaded.preprocessor.transform(frame)
    probabilities = loaded.model.predict_proba(transformed)[:, 1]
    return [float(p) for p in probabilities]
