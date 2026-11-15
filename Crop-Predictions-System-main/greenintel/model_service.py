"""
The only module in the web layer that touches a model artifact.

Everything the routes need to know about the model is behind this interface, so
swapping Random Forest for a stacking ensemble -- or retraining -- never requires
editing a Flask route.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contract import (
    FALLBACK_SUPPORT,
    FEATURES,
    SUPPORT_TOLERANCE,
    FeatureVector,
)

log = logging.getLogger(__name__)

BUNDLE_VERSION = 1


class ModelUnavailable(RuntimeError):
    """The service has no usable model. Routes translate this into HTTP 503."""


@dataclass(frozen=True)
class Prediction:
    crop: str
    confidence: float          # 0-100
    top_k: list[dict[str, float]]
    reliability: str           # "ok" | "low_confidence" | "out_of_distribution"
    out_of_support: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.crop,
            "confidence": round(self.confidence, 2),
            "top_k": self.top_k,
            "reliability": self.reliability,
            "out_of_support_features": self.out_of_support,
        }


class ModelService:
    """
    Loads a model bundle once per process and serves predictions from it.

    Thread safety: scikit-learn estimators are read-only after fit, so concurrent
    predict() calls are safe. The lock only guards *reloading*, which swaps the
    whole state atomically rather than mutating it in place.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._meta: dict[str, Any] = {}
        self._support: dict[str, tuple[float, float]] = dict(FALLBACK_SUPPORT)
        self._min_confidence: float = 0.40
        self._top_k: int = 3
        self._load_error: str | None = "not loaded"

    # ---------------------------------------------------------------- loading

    def load(
        self,
        bundle_path: Path,
        legacy_path: Path | None = None,
        min_confidence: float = 0.40,
        top_k: int = 3,
    ) -> bool:
        """
        Load artifacts/crop_model.joblib, falling back to a legacy bare model.pkl.

        Never raises: a failed load leaves the service in a degraded state that
        /health reports honestly and /predict answers with 503. An exception here
        would kill the worker at import time and give users a blank 502 instead.
        """
        with self._lock:
            self._min_confidence = min_confidence
            self._top_k = top_k
            try:
                if bundle_path.exists():
                    self._load_bundle(bundle_path)
                elif legacy_path and legacy_path.exists():
                    self._load_legacy(legacy_path)
                else:
                    raise FileNotFoundError(
                        f"no model artifact at {bundle_path} or {legacy_path}"
                    )
                self._smoke_test()
                self._load_error = None
                log.info(
                    "model loaded",
                    extra={"model": self._meta.get("model_name"),
                           "source": self._meta.get("source"),
                           "classes": len(self._meta.get("classes", []))},
                )
                return True
            except Exception as exc:  # noqa: BLE001 - deliberate: degrade, don't crash
                self._model = None
                self._load_error = f"{type(exc).__name__}: {exc}"
                log.error("model load failed: %s", self._load_error)
                return False

    def _load_bundle(self, path: Path) -> None:
        import joblib

        bundle = joblib.load(path)
        if not isinstance(bundle, Mapping) or "model" not in bundle:
            raise TypeError(f"{path.name} is not a GreenIntel model bundle")

        features = tuple(bundle.get("features", ()))
        if features != FEATURES:
            raise ValueError(
                f"bundle feature order {features} does not match the application "
                f"contract {FEATURES}; retrain with the current train.py"
            )
        self._check_sklearn_version(bundle.get("sklearn_version"))

        self._model = bundle["model"]
        self._support = {k: tuple(v) for k, v in bundle.get("support", FALLBACK_SUPPORT).items()}
        self._meta = {
            "source": str(path),
            "bundle_version": bundle.get("bundle_version", 0),
            "model_name": bundle.get("model_name", type(bundle["model"]).__name__),
            "trained_at": bundle.get("trained_at"),
            "sklearn_version": bundle.get("sklearn_version"),
            "data_sha256": bundle.get("data_sha256"),
            "classes": list(getattr(bundle["model"], "classes_", [])),
            "metrics": bundle.get("metrics", {}),
            "degraded": False,
        }

    def _load_legacy(self, path: Path) -> None:
        """
        Accept the original pickle.dump(rf_model) artifact so the app runs before
        anyone has rerun training -- but record that it is untrusted.

        Unpickling executes arbitrary code. We only do it for a path the operator
        configured, never for anything a request supplied.
        """
        import pickle

        with path.open("rb") as fh:
            model = pickle.load(fh)

        fitted = tuple(getattr(model, "feature_names_in_", ()))
        if fitted and fitted != FEATURES:
            raise ValueError(
                f"legacy model was fitted on {fitted}, application contract is {FEATURES}"
            )
        self._model = model
        self._support = dict(FALLBACK_SUPPORT)
        self._meta = {
            "source": str(path),
            "bundle_version": 0,
            "model_name": type(model).__name__,
            "trained_at": None,
            "sklearn_version": None,
            "data_sha256": None,
            "classes": list(getattr(model, "classes_", [])),
            "metrics": {},
            "degraded": True,
            "degraded_reason": (
                "legacy bare pickle: no provenance, no recorded metrics, no training "
                "support bounds. Run train.py to produce a versioned bundle."
            ),
        }
        log.warning("loaded LEGACY artifact %s - provenance unknown", path)

    @staticmethod
    def _check_sklearn_version(trained_with: str | None) -> None:
        if not trained_with:
            return
        import sklearn

        running = sklearn.__version__
        if running.split(".")[:2] != trained_with.split(".")[:2]:
            # Loud, but not fatal: blocking startup on a patch bump is worse than
            # serving with a logged warning an operator can act on.
            log.warning(
                "sklearn version drift: artifact trained with %s, running %s. "
                "Unpickling across minor versions can silently change predictions.",
                trained_with, running,
            )

    def _smoke_test(self) -> None:
        """Prove the loaded object can actually answer before we serve traffic."""
        probe = pd.DataFrame(
            [[(lo + hi) / 2 for lo, hi in (self._support[f] for f in FEATURES)]],
            columns=list(FEATURES),
        )
        result = self._model.predict(probe)
        if len(result) != 1:
            raise RuntimeError("smoke test returned an unexpected shape")

    # ------------------------------------------------------------- inference

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def support(self) -> dict[str, tuple[float, float]]:
        return dict(self._support)

    def _require(self) -> Any:
        if self._model is None:
            raise ModelUnavailable(self._load_error or "model not loaded")
        return self._model

    def predict_one(self, fv: FeatureVector) -> Prediction:
        model = self._require()
        frame = fv.to_frame()
        proba = self._proba(model, frame)

        if proba is None:
            crop = str(model.predict(frame)[0])
            return Prediction(crop, 0.0, [], self._reliability(0.0, fv.out_of_support), fv.out_of_support)

        row = proba[0]
        classes = np.asarray(model.classes_)
        order = np.argsort(row)[::-1][: self._top_k]
        top_k = [{"crop": str(classes[i]), "probability": round(float(row[i]) * 100, 2)} for i in order]
        confidence = float(row[order[0]]) * 100

        return Prediction(
            crop=str(classes[order[0]]),
            confidence=confidence,
            top_k=top_k,
            reliability=self._reliability(confidence, fv.out_of_support),
            out_of_support=fv.out_of_support,
        )

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Batch inference for CSV upload.

        Takes a frame that already contains the canonical feature columns and
        returns a copy with prediction columns appended. Selecting FEATURES here
        -- rather than trusting the caller's column order -- is what makes the
        batch path and the single path provably consistent.
        """
        model = self._require()
        X = df.loc[:, list(FEATURES)].astype("float64")

        out = df.copy()
        out["predicted_crop"] = model.predict(X)

        proba = self._proba(model, X)
        if proba is None:
            out["confidence_pct"] = np.nan
            out["reliability"] = "unknown"
            return out

        confidence = np.round(proba.max(axis=1) * 100, 2)
        out["confidence_pct"] = confidence

        # Vectorised support check. The obvious loop (iterrows + per-row dict)
        # is O(rows) Python-level work and dominates batch latency well before
        # the 5,000-row upload cap; this is the same logic in one pass of numpy.
        lo = np.array([self._support[f][0] for f in FEATURES], dtype="float64")
        hi = np.array([self._support[f][1] for f in FEATURES], dtype="float64")
        margin = (hi - lo) * SUPPORT_TOLERANCE
        values = X.to_numpy(dtype="float64")
        outside = (values < (lo - margin)) | (values > (hi + margin))

        reliability = np.where(
            outside.any(axis=1),
            "out_of_distribution",
            np.where(confidence < self._min_confidence * 100, "low_confidence", "ok"),
        )
        out["reliability"] = reliability
        # Name the offending columns, so a user can see WHICH reading was odd.
        feature_names = np.array(FEATURES)
        out["out_of_support"] = [
            ",".join(feature_names[row]) if row.any() else "" for row in outside
        ]
        return out

    @staticmethod
    def _proba(model: Any, X: pd.DataFrame) -> np.ndarray | None:
        if not hasattr(model, "predict_proba"):
            return None
        try:
            return np.asarray(model.predict_proba(X))
        except Exception:  # noqa: BLE001 - a model without usable probabilities
            log.warning("predict_proba failed; serving labels without confidence", exc_info=True)
            return None

    def _reliability(self, confidence: float, out_of_support: list[str]) -> str:
        if out_of_support:
            return "out_of_distribution"
        if confidence and confidence < self._min_confidence * 100:
            return "low_confidence"
        return "ok"

    # ------------------------------------------------------------------ meta

    def health(self) -> dict[str, Any]:
        return {
            "model_loaded": self.ready,
            "degraded": bool(self._meta.get("degraded")),
            "degraded_reason": self._meta.get("degraded_reason"),
            "model_name": self._meta.get("model_name"),
            "trained_at": self._meta.get("trained_at"),
            "sklearn_version": self._meta.get("sklearn_version"),
            "n_classes": len(self._meta.get("classes", [])),
            "error": self._load_error,
        }

    def metrics(self) -> dict[str, Any]:
        return dict(self._meta.get("metrics") or {})

    def classes(self) -> list[str]:
        return [str(c) for c in self._meta.get("classes", [])]


def load_metrics_file(path: Path) -> dict[str, Any]:
    """Read artifacts/metrics.json, the single source of truth for displayed scores."""
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        log.warning("metrics file missing at %s; /supervised will show no scores", path)
    except json.JSONDecodeError as exc:
        log.error("metrics file at %s is not valid JSON: %s", path, exc)
    return {}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()
