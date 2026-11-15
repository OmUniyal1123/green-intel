"""
The data contract between the analytics layer and the web layer.

This module is the ONE place that knows what a feature vector looks like.
Both the training script and every Flask route import from here, so the
"feature names seen at fit time" class of bug cannot reappear.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# Canonical feature order. MUST match the column order used at fit time.
FEATURES: tuple[str, ...] = (
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall",
)

# Lowercase -> canonical, so uploaded CSV headers can be matched case-insensitively
# without ever renaming the columns we hand to the estimator.
_CANONICAL = {f.lower(): f for f in FEATURES}

# Physically impossible values. Outside these we reject the request outright.
HARD_LIMITS: dict[str, tuple[float, float]] = {
    "N": (0.0, 400.0),
    "P": (0.0, 400.0),
    "K": (0.0, 600.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 5000.0),
}

# Observed min/max in Crop_recommendation.csv. Inside these the model is
# interpolating; outside it is extrapolating and its confidence is meaningless.
# train.py recomputes this from the actual training data and stores it in the
# bundle; these values are only the fallback for a legacy bare-estimator pickle.
FALLBACK_SUPPORT: dict[str, tuple[float, float]] = {
    "N": (0.0, 140.0),
    "P": (5.0, 145.0),
    "K": (5.0, 205.0),
    "temperature": (8.826, 43.675),
    "humidity": (14.258, 99.982),
    "ph": (3.505, 9.935),
    "rainfall": (20.211, 298.560),
}

# How far outside the observed support we tolerate before flagging. 10% of the
# observed span on each side absorbs ordinary measurement noise at the edges.
SUPPORT_TOLERANCE = 0.10


class ValidationError(ValueError):
    """Raised when caller-supplied features cannot be turned into a feature vector."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class FeatureVector:
    """A validated, correctly-ordered set of features plus its reliability flags."""

    values: dict[str, float]
    out_of_support: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Build a single-row frame whose columns are exactly FEATURES, in order."""
        return pd.DataFrame([[self.values[f] for f in FEATURES]], columns=list(FEATURES))


def canonicalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename a user CSV's headers to the canonical casing. Unknown headers are kept."""
    renamed = {c: _CANONICAL.get(str(c).strip().lower(), c) for c in df.columns}
    return df.rename(columns=renamed)


def missing_features(df: pd.DataFrame) -> list[str]:
    return [f for f in FEATURES if f not in df.columns]


def parse_features(
    payload: Mapping[str, Any],
    support: Mapping[str, tuple[float, float]] | None = None,
) -> FeatureVector:
    """
    Turn an untrusted mapping (JSON body or form dict) into a FeatureVector.

    Raises ValidationError listing *every* problem, not just the first one, so the
    caller can fix the whole form in one round trip.
    """
    support = support or FALLBACK_SUPPORT
    values: dict[str, float] = {}
    errors: list[str] = []

    for name in FEATURES:
        raw = payload.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors.append(f"{name} is required")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number (got {raw!r})")
            continue
        if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
            errors.append(f"{name} must be a finite number")
            continue
        lo, hi = HARD_LIMITS[name]
        if not lo <= value <= hi:
            errors.append(f"{name} must be between {lo:g} and {hi:g} (got {value:g})")
            continue
        values[name] = value

    if errors:
        raise ValidationError(errors)

    return FeatureVector(values=values, out_of_support=flag_out_of_support(values, support))


def flag_out_of_support(
    values: Mapping[str, float],
    support: Mapping[str, tuple[float, float]],
) -> list[str]:
    """Return the features that fall outside the model's training support."""
    flagged = []
    for name, value in values.items():
        bounds = support.get(name)
        if not bounds:
            continue
        lo, hi = bounds
        margin = (hi - lo) * SUPPORT_TOLERANCE
        if not (lo - margin) <= value <= (hi + margin):
            flagged.append(name)
    return flagged
