"""Transcript-segment classification for lecture transcripts.

Target labels (agreed with the project brief):

    QUESTION | INFORMATION | DISCUSSION | DECISION | ACTION_ITEM

The active implementation is selected through one interface:

* ``TrainedNaiveBayesClassifier`` — supervised word/bigram model trained from
  the checked-in labeled lecture-sentence dataset; it has no external runtime
  dependencies.
* ``TransformerSegmentClassifier`` — zero-shot classification with a pretrained
  NLI transformer (default ``typeform/distilbert-base-uncased-mnli``).
* ``RuleBasedClassifier`` — deterministic keyword/pattern fallback.

``auto`` prefers the trained model, then the optional transformer, then the
baseline. Each prediction records its method and one of the fixed labels above.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.core.config import settings

logger = logging.getLogger(__name__)

LABELS: tuple[str, ...] = ("QUESTION", "INFORMATION", "DISCUSSION", "DECISION", "ACTION_ITEM")

# Human-readable descriptions used as the zero-shot hypothesis targets.
ZERO_SHOT_LABEL_NAMES: dict[str, str] = {
    "QUESTION": "a question asked by a participant",
    "INFORMATION": "an explanation or factual statement by the presenter",
    "DISCUSSION": "an open discussion or exchange of opinions",
    "DECISION": "a decision that has been made",
    "ACTION_ITEM": "a task or instruction someone is asked to carry out",
}

DEFAULT_ZERO_SHOT_MODEL = "typeform/distilbert-base-uncased-mnli"
TRAINED_MODEL_PATH = Path(__file__).with_name("data") / "segment_classifier.json"
TRAINED_MODEL_METHOD = "trained-naive-bayes-v1"
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@dataclass
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    method: str = "unknown"


class SegmentClassifier(Protocol):
    method: str

    def classify(self, texts: list[str]) -> list[Prediction]: ...


# --------------------------------------------------------------------------- #
# Baseline: deterministic pattern scoring
# --------------------------------------------------------------------------- #
def _W(alternation: str) -> re.Pattern[str]:
    """Compiles a ``|``-separated list of literal phrases into one word-bounded pattern."""
    parts = [part.strip() for part in alternation.split("|") if part.strip()]
    return re.compile(r"\b(?:" + "|".join(re.escape(part) for part in parts) + r")\b", re.IGNORECASE)

_QUESTION_STARTERS = re.compile(
    r"^(what|why|how|which|when|who|whom|where|whose|is|are|was|were|do|does|did|can|could|"
    r"should|would|will|may|might|any)\b",
    re.IGNORECASE,
)

# (pattern, weight) per label. Weights are hand-tuned on the labelled dev
# samples in backend/tests/data; they are not claimed to be optimal.
_PATTERNS: dict[str, list[tuple[re.Pattern[str], float]]] = {
    "QUESTION": [
        (re.compile(r"\?\s*$"), 3.0),
        (_QUESTION_STARTERS, 2.0),
        (_W("can you|could you|would you|any questions|does anyone|what about|"
            "how do we|how does|is it possible|do you know|do we need"), 1.5),
    ],
    "INFORMATION": [
        (_W("is defined as|refers to|is called|consists of|means that|is a|are a|"
            "is the|are the|is an"), 1.5),
        (_W("for example|for instance|such as|note that|remember that|in other words|"
            "because of|the reason"), 1.2),
        (re.compile(r"\b\d+(\.\d+)?\s*(%|percent|ms|mb|gb|layers|parameters|dimensions)\b", re.I), 0.8),
    ],
    "DISCUSSION": [
        (_W("let's discuss|let us discuss|think about|in my opinion|from my perspective|"
            "some people|on the other hand|any thoughts|what do you think|let's compare|"
            "let us compare|difference between|debate"), 2.2),
        (_W("however|but then|might be|it depends|in general"), 0.8),
    ],
    "DECISION": [
        (_W("we will|we'll|we have decided|we decided|let's go with|let us go with|"
            "we are going to|we agreed|has been decided|the final decision|final answer|"
            "we settle on|we'll use|we will use|it is settled"), 2.6),
        (_W("conclusion|conclusion is|so the plan is|we are sticking with"), 1.2),
    ],
    "ACTION_ITEM": [
        (_W("please|make sure|don't forget|do not forget|remember to|you need to|"
            "you should|you must|be sure to|submit|submission|hand in|deadline|due by|"
            "due on|by next|for next class|before the next class|complete the|"
            "read chapter|upload|revise|prepare"), 2.6),
        (re.compile(
            r"^(submit|read|complete|review|prepare|install|implement|check|watch|solve|"
            r"finish|send|upload|revise|study|write)\b",
            re.IGNORECASE,
        ), 1.5),
    ],
}

# Declarative statements are the most common segment type, so a small prior
# keeps unlabelled material out of the rarer classes.
_INFORMATION_PRIOR = 1.0
_EPSILON = 1e-6


class RuleBasedClassifier:
    """Deterministic baseline. Method string is recorded on every prediction."""

    method = "baseline-pattern-v1"

    def classify(self, texts: list[str]) -> list[Prediction]:
        return [self._classify_one(t) for t in texts]

    def _classify_one(self, text: str) -> Prediction:
        scores: dict[str, float] = {label: 0.0 for label in LABELS}
        matched = False

        for label, patterns in _PATTERNS.items():
            for pattern, weight in patterns:
                if pattern.search(text):
                    scores[label] += weight
                    matched = True

        if not matched:
            # No signal at all: report the prior as a weak, uniform guess instead
            # of pretending the text confidently belongs to `INFORMATION`.
            uniform = round(1 / len(LABELS), 4)
            return Prediction(
                label="INFORMATION",
                confidence=uniform,
                scores={label: uniform for label in LABELS},
                method=self.method,
            )

        scores["INFORMATION"] += _INFORMATION_PRIOR
        total = sum(scores.values()) + _EPSILON
        normalised = {label: round(value / total, 4) for label, value in scores.items()}
        best_label = max(normalised, key=lambda k: normalised[k])
        return Prediction(
            label=best_label,
            confidence=normalised[best_label],
            scores=normalised,
            method=self.method,
        )


# --------------------------------------------------------------------------- #
# Supervised model: multinomial Naive Bayes
# --------------------------------------------------------------------------- #
def _features(text: str) -> Counter[str]:
    tokens = _TOKEN.findall(text.casefold())
    features = Counter(tokens)
    features.update(
        f"__bigram__{left}_{right}" for left, right in zip(tokens, tokens[1:])
    )
    if tokens:
        features[f"__start__{tokens[0]}"] += 1
        features[f"__end__{tokens[-1]}"] += 1
    return features


def train_naive_bayes(
    texts: list[str], labels: list[str], alpha: float = 0.5
) -> dict:
    """Train a compact multinomial Naive Bayes model using word and bigram features."""
    if len(texts) != len(labels) or not texts:
        raise ValueError("Training texts and labels must be non-empty and have equal length.")
    if alpha <= 0:
        raise ValueError("Smoothing alpha must be greater than zero.")

    documents = Counter({label: 0 for label in LABELS})
    feature_counts = {label: Counter() for label in LABELS}
    for text, label in zip(texts, labels, strict=True):
        if label not in LABELS:
            raise ValueError(f"Unknown classifier label: {label}")
        documents[label] += 1
        feature_counts[label].update(_features(text))

    missing = [label for label, count in documents.items() if not count]
    if missing:
        raise ValueError(f"Training data is missing examples for: {', '.join(missing)}")

    return {
        "format_version": 1,
        "method": TRAINED_MODEL_METHOD,
        "labels": list(LABELS),
        "alpha": alpha,
        "documents": dict(documents),
        "feature_counts": {
            label: dict(counts) for label, counts in feature_counts.items()
        },
        "feature_totals": {
            label: sum(counts.values()) for label, counts in feature_counts.items()
        },
        "vocabulary": sorted(
            {feature for counts in feature_counts.values() for feature in counts}
        ),
    }


class TrainedNaiveBayesClassifier:
    """Loads the locally trained, dependency-free segment classifier."""

    method = TRAINED_MODEL_METHOD

    def __init__(self, model_path: Path = TRAINED_MODEL_PATH) -> None:
        with model_path.open(encoding="utf-8") as handle:
            self._set_model(json.load(handle))

    @classmethod
    def from_model(cls, model: dict) -> TrainedNaiveBayesClassifier:
        classifier = cls.__new__(cls)
        classifier._set_model(model)
        return classifier

    def _set_model(self, model: dict) -> None:
        if (
            model.get("format_version") != 1
            or model.get("labels") != list(LABELS)
            or not isinstance(model.get("vocabulary"), list)
        ):
            raise ValueError("The trained classifier file has an unsupported format.")

        self._alpha = float(model["alpha"])
        self._documents = model["documents"]
        self._feature_counts = {
            label: model["feature_counts"][label] for label in LABELS
        }
        self._feature_totals = model["feature_totals"]
        self._vocabulary_size = len(model["vocabulary"])
        if self._alpha <= 0 or self._vocabulary_size == 0:
            raise ValueError("The trained classifier file contains invalid model values.")

    def classify(self, texts: list[str]) -> list[Prediction]:
        predictions: list[Prediction] = []
        total_documents = sum(self._documents.values())
        vocabulary_size = self._vocabulary_size

        for text in texts:
            features = _features(text)
            log_scores: dict[str, float] = {}
            for label in LABELS:
                document_count = self._documents[label]
                score = math.log(document_count / total_documents)
                denominator = self._feature_totals[label] + self._alpha * vocabulary_size
                for feature, count in features.items():
                    probability = (
                        self._feature_counts[label].get(feature, 0) + self._alpha
                    ) / denominator
                    score += count * math.log(probability)
                log_scores[label] = score

            highest = max(log_scores.values())
            exponentials = {
                label: math.exp(score - highest) for label, score in log_scores.items()
            }
            total = sum(exponentials.values())
            scores = {
                label: round(exponentials[label] / total, 4) for label in LABELS
            }
            best_label = max(scores, key=lambda label: scores[label])
            predictions.append(
                Prediction(
                    label=best_label,
                    confidence=scores[best_label],
                    scores=scores,
                    method=self.method,
                )
            )
        return predictions


# --------------------------------------------------------------------------- #
# Optional model: zero-shot NLI transformer
# --------------------------------------------------------------------------- #
def transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None and (
        importlib.util.find_spec("torch") is not None
    )


class TransformerSegmentClassifier:
    """Zero-shot classification with a pretrained MNLI model (CPU, no fine-tuning)."""

    def __init__(self, model_name: str = DEFAULT_ZERO_SHOT_MODEL) -> None:
        from transformers import pipeline  # lazy: heavy dependency

        self.model_name = model_name
        self.method = f"zero-shot:{model_name}"
        logger.info("Loading zero-shot classifier '%s' (first run downloads weights)…", model_name)
        self._pipeline = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=-1,  # CPU
        )

    def classify(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        candidate_labels = [ZERO_SHOT_LABEL_NAMES[label] for label in LABELS]
        results = self._pipeline(
            texts,
            candidate_labels=candidate_labels,
            hypothesis_template="This segment is {}.",
            batch_size=16,
        )
        if isinstance(results, dict):  # pipeline returns a dict for a single input
            results = [results]

        predictions: list[Prediction] = []
        for result in results:
            raw_scores = dict(zip(result["labels"], result["scores"], strict=False))
            # Map the human-readable hypothesis labels back to our enum.
            scores = {
                label: round(float(raw_scores.get(name, 0.0)), 4)
                for label, name in ZERO_SHOT_LABEL_NAMES.items()
            }
            best_label = max(scores, key=lambda k: scores[k])
            predictions.append(
                Prediction(
                    label=best_label,
                    confidence=scores[best_label],
                    scores=scores,
                    method=self.method,
                )
            )
        return predictions


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
_classifier_cache: SegmentClassifier | None = None


class ClassifierUnavailable(RuntimeError):
    """Raised when a real classifier was required but could not be loaded."""


def get_classifier() -> SegmentClassifier:
    """Resolves the configured classifier once and caches it for the process."""
    global _classifier_cache
    if _classifier_cache is not None:
        return _classifier_cache

    backend = settings.segment_classifier_backend.lower()
    if backend == "baseline":
        _classifier_cache = RuleBasedClassifier()
        return _classifier_cache

    if backend in {"auto", "trained"} and TRAINED_MODEL_PATH.is_file():
        try:
            _classifier_cache = TrainedNaiveBayesClassifier()
            return _classifier_cache
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if backend == "trained":
                raise ClassifierUnavailable(
                    f"Could not load the trained classifier: {exc}"
                ) from exc
            logger.warning("Trained classifier unavailable (%s); trying other backends.", exc)
    elif backend == "trained":
        raise ClassifierUnavailable(
            f"Trained model not found at {TRAINED_MODEL_PATH}. "
            "Run scripts\\train_classifier.py --generate-data from backend/."
        )

    if transformers_available():
        try:
            _classifier_cache = TransformerSegmentClassifier()
            return _classifier_cache
        except Exception as exc:  # noqa: BLE001 - fall back only in "auto" mode
            if backend == "real":
                raise ClassifierUnavailable(
                    f"Could not load the transformer classifier: {exc}"
                ) from exc
            logger.warning(
                "Transformer classifier unavailable (%s). Falling back to the "
                "pattern baseline — predictions will be labelled '%s'.",
                exc,
                RuleBasedClassifier.method,
            )
    elif backend == "real":
        raise ClassifierUnavailable(
            "SEGMENT_CLASSIFIER_BACKEND=real but transformers/torch are not installed. "
            "Install them with: .venv\\Scripts\\python.exe -m pip install -r requirements-ml.txt"
        )
    else:
        logger.info(
            "transformers/torch not installed — using the pattern baseline (%s).",
            RuleBasedClassifier.method,
        )

    _classifier_cache = RuleBasedClassifier()
    return _classifier_cache
