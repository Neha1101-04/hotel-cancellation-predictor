"""Load the saved model artifact and the frozen training reference values."""
from __future__ import annotations
import json, warnings
from dataclasses import dataclass
from pathlib import Path
import joblib
import sklearn

from .config import (MODEL_PATH, REFERENCE_PATH, FEATURE_ORDER,
                     TRAINING_SKLEARN_VERSION)

REFERENCE_KEYS = ["price_mean", "response_mean", "response_clip_lower",
                  "response_clip_upper", "response_median_after_clip"]


class ModelLoadError(Exception):
    pass


@dataclass(frozen=True)
class ModelBundle:
    model: object
    threshold: float
    reference: dict
    known_deposit_policies: list
    runtime_sklearn: str
    training_sklearn: str
    version_warning: str | None

    @property
    def estimator_name(self) -> str:
        return type(self.model.named_steps["model"]).__name__

    @property
    def estimator_params(self) -> dict:
        p = self.model.named_steps["model"].get_params()
        keys = ["n_estimators", "max_depth", "min_samples_leaf",
                "min_samples_split", "max_features", "class_weight"]
        return {k: p.get(k) for k in keys}


def load_reference(path: Path = REFERENCE_PATH) -> dict:
    if not Path(path).exists():
        raise ModelLoadError(
            f"{Path(path).name} not found. Run scripts/generate_reference_values.py with "
            "the ORIGINAL training modification and communication files to create it.")
    ref = json.loads(Path(path).read_text())
    missing = [k for k in REFERENCE_KEYS if k not in ref]
    if missing:
        raise ModelLoadError(f"reference_values.json is missing keys: {missing}")
    return ref


def load_bundle(model_path: Path = MODEL_PATH, reference_path: Path = REFERENCE_PATH) -> ModelBundle:
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelLoadError(f"Model file not found: {model_path.name}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            art = joblib.load(model_path)
        except Exception as exc:  # corrupted / incompatible pickle
            raise ModelLoadError(f"Could not load model artifact: {exc}") from exc
    if not isinstance(art, dict) or "model" not in art or "threshold" not in art:
        raise ModelLoadError("Artifact must be a dict with 'model' and 'threshold' keys.")
    model, threshold = art["model"], float(art["threshold"])
    if not hasattr(model, "predict_proba"):
        raise ModelLoadError("Stored model has no predict_proba().")
    if not 0.0 < threshold < 1.0:
        raise ModelLoadError(f"Stored threshold {threshold} is outside (0, 1).")
    names = list(getattr(model, "feature_names_in_", []))
    if names != FEATURE_ORDER:
        raise ModelLoadError(f"Model expects features {names}, application provides {FEATURE_ORDER}.")
    try:
        cats = [str(c) for c in model.named_steps["preprocessor"]
                .named_transformers_["cat"].categories_[0]]
    except Exception:
        cats = []
    vwarn = None
    if any("InconsistentVersion" in type(w.message).__name__ for w in caught) or \
            sklearn.__version__ != TRAINING_SKLEARN_VERSION:
        vwarn = (f"Model was trained with scikit-learn {TRAINING_SKLEARN_VERSION}; this environment runs "
                 f"{sklearn.__version__}. Install scikit-learn=={TRAINING_SKLEARN_VERSION} for guaranteed fidelity.")
    return ModelBundle(model, threshold, load_reference(reference_path), cats,
                       sklearn.__version__, TRAINING_SKLEARN_VERSION, vwarn)
