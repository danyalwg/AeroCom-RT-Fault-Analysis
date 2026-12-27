from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import AppConfig
from src.enhanced_features import audio_file_to_named_feature_array


@dataclass(frozen=True)
class ClassifierMember:
    fault: str
    display_name: str
    threshold: float
    reliability: float
    test_metrics: dict[str, float]
    feature_names: tuple[str, ...]
    model: Any


class HybridClassifierSuite:
    """Cached runtime for the six independently trained one-vs-rest classifiers."""

    def __init__(self, bundle_root: Path) -> None:
        self.bundle_root = bundle_root.resolve()
        manifest_path = self.bundle_root / "hybrid_classifier_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Hybrid classifier manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        self.feature_names = tuple(str(name) for name in self.manifest.get("feature_names", []))
        self.compatibility_warnings: list[str] = []
        self.members: list[ClassifierMember] = []
        for item in self.manifest.get("classifiers", []):
            model_path = (self.bundle_root / str(item["model_path"])).resolve()
            if self.bundle_root not in model_path.parents:
                raise ValueError(f"Classifier path escapes its bundle: {model_path}")
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                payload = joblib.load(model_path)
            self.compatibility_warnings.extend(
                str(item_warning.message)
                for item_warning in captured
                if "version" in str(item_warning.message).lower()
            )
            metrics = dict(payload.get("test_metrics", {}))
            f1 = float(metrics.get("f1", item.get("test_f1", 0.0)) or 0.0)
            auc = float(metrics.get("roc_auc", item.get("test_roc_auc", 0.0)) or 0.0)
            # Reliability is deliberately conservative. A weak clipping classifier must
            # not receive the same authority as the near-perfect hum/bandwidth models.
            reliability = float(np.clip(0.70 * f1 + 0.30 * max(0.0, 2.0 * auc - 1.0), 0.25, 0.995))
            self.members.append(
                ClassifierMember(
                    fault=str(payload.get("target_fault", item["fault"])),
                    display_name=str(item.get("display_name", item["fault"])),
                    threshold=float(payload.get("threshold", item.get("threshold", 0.5))),
                    reliability=reliability,
                    test_metrics={str(key): float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
                    feature_names=tuple(payload.get("feature_names", self.feature_names)),
                    model=payload["model"],
                )
            )

    @staticmethod
    def _positive_probability(model: Any, values: np.ndarray) -> float:
        probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
        classes = list(getattr(model, "classes_", getattr(model[-1], "classes_", [0, 1])))
        positive_index = classes.index(1) if 1 in classes else len(classes) - 1
        return float(np.clip(probabilities[0, positive_index], 1e-6, 1.0 - 1e-6))

    @staticmethod
    def _threshold_centered_support(probability: float, threshold: float) -> float:
        probability = float(np.clip(probability, 1e-6, 1.0 - 1e-6))
        threshold = float(np.clip(threshold, 1e-6, 1.0 - 1e-6))
        shifted_logit = math.log(probability / (1.0 - probability)) - math.log(threshold / (1.0 - threshold))
        return float(1.0 / (1.0 + math.exp(-shifted_logit)))

    def predict_file(self, audio_path: Path, config: AppConfig) -> dict[str, Any]:
        probabilities: dict[str, float] = {}
        supports: dict[str, float] = {}
        details: list[dict[str, Any]] = []
        feature_cache: dict[tuple[str, ...], np.ndarray] = {}
        for member in self.members:
            names = member.feature_names or self.feature_names
            if names not in feature_cache:
                feature_cache[names] = audio_file_to_named_feature_array(audio_path, config, names)
            values = feature_cache[names]
            probability = self._positive_probability(member.model, values)
            support = self._threshold_centered_support(probability, member.threshold)
            probabilities[member.fault] = probability
            supports[member.fault] = support
            details.append(
                {
                    "fault": member.fault,
                    "display_name": member.display_name,
                    "probability": probability,
                    "threshold": member.threshold,
                    "threshold_centered_support": support,
                    "detected": probability >= member.threshold,
                    "reliability": member.reliability,
                    "test_metrics": member.test_metrics,
                }
            )
        strongest_fault = max(supports, key=supports.get)
        healthy_support = float(np.clip(1.0 - max(supports.values(), default=0.0), 1e-6, 1.0 - 1e-6))
        vote_probabilities = {"healthy": healthy_support, **supports}
        predicted = max(vote_probabilities, key=vote_probabilities.get)
        return {
            "predicted_class": predicted,
            "confidence": vote_probabilities[predicted],
            "probabilities": probabilities,
            "supports": supports,
            "healthy_support": healthy_support,
            "strongest_fault": strongest_fault,
            "members": details,
            "runtime_compatibility": {
                "status": "warning" if self.compatibility_warnings else "compatible",
                "warnings": sorted(set(self.compatibility_warnings)),
            },
        }


_CACHE: dict[Path, HybridClassifierSuite] = {}


def load_hybrid_classifier_suite(project_root: Path) -> HybridClassifierSuite:
    root = (project_root / "data" / "models" / "latest" / "hybrid_classifiers").resolve()
    if root not in _CACHE:
        _CACHE[root] = HybridClassifierSuite(root)
    return _CACHE[root]
