"""Shared fixtures for the ML pipeline test suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from src.generate_synthetic_data import generate  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_df():
    """A small, fast synthetic dataset for tests that don't need the full
    60k-row generator run."""
    return generate(n_rows=2000, seed=123)
