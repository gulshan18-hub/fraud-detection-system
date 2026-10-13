"""
Structured logging setup for the API: request lifecycle, predictions,
model loading, errors, and DB operations -- never raw transaction payloads
(see spec section 16: don't log sensitive transaction info unnecessarily).
"""
from __future__ import annotations

import logging
import sys

from app.config import LOG_LEVEL


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    ))

    root = logging.getLogger("fraud_api")
    root.setLevel(LOG_LEVEL)
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False

    # Quiet down noisy third-party loggers at INFO; keep our own verbose.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
