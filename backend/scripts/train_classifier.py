"""Generate the labeled segment dataset and train the local classifier."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.classifier import (  # noqa: E402
    LABELS,
    TRAINED_MODEL_METHOD,
    TRAINED_MODEL_PATH,
    TrainedNaiveBayesClassifier,
    train_naive_bayes,
)

DATASET_PATH = BACKEND_DIR / "app" / "ml" / "data" / "segment_training.jsonl"
DEV_SET_PATH = BACKEND_DIR / "tests" / "data" / "labelled_segments.jsonl"

TOPICS = (
    "convolution",
    "max pooling",
    "kernel size",
    "stride",
    "padding",
    "feature map",
    "batch size",
    "learning rate",
    "gradient descent",
    "validation split",
    "attention mask",
    "token embedding",
    "loss function",
    "training epoch",
    "model checkpoint",
    "dropout",
    "batch normalization",
    "hidden state",
    "skip connections",
    "fully connected layer",
)

TEMPLATES: dict[str, tuple[str, ...]] = {
    "QUESTION": (
        "How does {topic} affect the result?",
        "Why is {topic} important in this part of the lecture?",
        "Which step uses {topic} during training?",
        "What changes when we adjust {topic}?",
        "When should the class apply {topic}?",
        "Can you explain the role of {topic}?",
        "Does {topic} change the result for this input?",
        "Are there any questions about {topic} before we move on?",
        "Is it possible to use {topic} with a different input?",
        "Will the exam include {topic}?",
    ),
    "INFORMATION": (
        "The lecture introduces {topic} in this section.",
        "The instructor explains {topic} before moving to the next concept.",
        "This diagram shows the role of {topic} in the overall workflow.",
        "The example on the board uses {topic} to explain the calculation.",
        "The term {topic} is defined as a part of this method.",
        "We can see {topic} in the results table for this example.",
        "This section explains the meaning of {topic} in context.",
        "For example, {topic} controls how the next value is calculated.",
    ),
    "DISCUSSION": (
        "One view is that {topic} matters more than the other factors.",
        "Some students prefer {topic}, while others favor a different approach.",
        "From one perspective, {topic} simplifies the example but hides detail.",
        "Opinions differ on whether {topic} is useful for this case.",
        "Some people argue that {topic} is useful, while others disagree.",
        "On the other hand, {topic} can make the method less flexible.",
        "In my opinion, {topic} is more useful when the input is complex.",
        "Any thoughts on the trade-off around {topic}?",
        "The trade-off around {topic} depends on which goal we value most.",
        "A useful comparison is how {topic} behaves in the two approaches.",
    ),
    "DECISION": (
        "We have decided to use {topic} for the final example.",
        "The class agreed to use {topic} for this project.",
        "Our final choice is {topic}.",
        "We settled on {topic} after comparing the alternatives.",
        "The decision is to keep {topic} unchanged for the next experiment.",
        "After reviewing the options, we will proceed with {topic}.",
        "Everyone agreed to choose {topic} as the default for this exercise.",
        "We have selected {topic} for the course demonstration.",
        "It is settled that {topic} is part of the final decision.",
        "Let us go with {topic} because it fits the project requirements.",
    ),
    "ACTION_ITEM": (
        "Please review {topic} before the next class.",
        "Submit your notes on {topic} by Friday.",
        "Make sure your lab report explains {topic}.",
        "Remember to check {topic} before you upload the assignment.",
        "Everyone should complete the exercise on {topic} before class.",
        "After the lecture, upload your worksheet about {topic} to the course portal.",
        "You need to revise {topic} before the upcoming quiz.",
        "Read the section about {topic} and bring one example to class.",
        "Send your finished work on {topic} to your group leader.",
        "Before next week, prepare a short explanation of {topic}.",
    ),
}

QUIZ_SUBJECTS = (
    "the current unit",
    "kernel size and stride",
    "the material from today's lecture",
    "the first three chapters",
    "the examples from the lab",
)
QUIZ_ANNOUNCEMENTS = (
    "There will be a short quiz on {subject} at the start of next class.",
    "A quiz covering {subject} is scheduled for Thursday.",
    "The instructor announced a quiz about {subject} for the next class.",
    "A short quiz on {subject} will take place during next week's session.",
)
FACTUAL_INFORMATION = (
    "A convolution applies the same filter to nearby regions of an input.",
    "Max pooling retains the strongest response within each small region.",
    "Parameter sharing lets one filter reuse the same weights across locations.",
    "A dense layer connects each input feature to every output unit.",
    "Valid padding adds no extra border values around the input.",
    "Deeper network layers can represent more complex patterns.",
    "A hidden state carries information from earlier time steps.",
    "Dropout temporarily disables selected units during training.",
    "Batch normalization rescales activations using batch statistics.",
    "Stride determines the distance the filter moves between positions.",
    "The learning rate controls the size of each parameter update.",
    "A validation split holds examples aside for model evaluation.",
    "An attention mask identifies which tokens the model should ignore.",
    "Token embeddings map words into vectors used by the model.",
    "Cross entropy measures the difference between predicted and correct classes.",
    "A residual connection adds a block's input to its output.",
    "Recall measures how many of the actual positive examples were found.",
    "One training epoch is a complete pass through the training examples.",
    "A feature map contains the values produced by a convolutional filter.",
    "Regularization discourages overly complex models and can reduce overfitting.",
)


def _examples() -> list[dict[str, str]]:
    examples = [
        {"text": template.format(topic=topic), "label": label}
        for label in LABELS
        for template in TEMPLATES[label]
        for topic in TOPICS
    ]
    examples.extend(
        {"text": template.format(subject=subject), "label": "INFORMATION"}
        for template in QUIZ_ANNOUNCEMENTS
        for subject in QUIZ_SUBJECTS
    )
    examples.extend({"text": text, "label": "INFORMATION"} for text in FACTUAL_INFORMATION)

    counts = Counter(example["label"] for example in examples)
    if counts != Counter({label: 200 for label in LABELS}):
        raise ValueError(f"Dataset must contain 200 examples per label, got {dict(counts)}.")
    if len({example["text"].casefold() for example in examples}) != len(examples):
        raise ValueError("Generated dataset contains duplicate sentences.")
    return examples


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record.get("text"), str) or not isinstance(record.get("label"), str):
                raise ValueError(f"{path}:{line_number}: expected string text and label fields.")
            label = record["label"].strip().upper()
            if label not in LABELS:
                raise ValueError(f"{path}:{line_number}: unknown label {label!r}.")
            records.append({"text": record["text"].strip(), "label": label})
    if not records:
        raise ValueError(f"No training examples found in {path}.")
    return records


def _accuracy(
    classifier: TrainedNaiveBayesClassifier, records: list[dict[str, str]]
) -> tuple[float, dict]:
    predictions = classifier.classify([row["text"] for row in records])
    confusion = {label: Counter() for label in LABELS}
    for row, prediction in zip(records, predictions, strict=True):
        confusion[row["label"]][prediction.label] += 1
    correct = sum(confusion[label][label] for label in LABELS)
    matrix = {
        actual: {guess: confusion[actual][guess] for guess in LABELS}
        for actual in LABELS
    }
    return correct / len(records), matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the lecture segment classifier.")
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Regenerate the checked-in 200-sentences-per-label JSONL dataset before training.",
    )
    parser.add_argument("--data", type=Path, default=DATASET_PATH, help="Training JSONL file.")
    parser.add_argument("--model", type=Path, default=TRAINED_MODEL_PATH, help="Output model JSON.")
    parser.add_argument(
        "--minimum-accuracy",
        type=float,
        default=0.70,
        help="Minimum accuracy required on the project's hand-labeled dev set.",
    )
    args = parser.parse_args()

    if args.generate_data:
        examples = _examples()
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples),
            encoding="utf-8",
        )
        print(f"Generated {len(examples)} labeled sentences at {args.data}")

    training = _read_jsonl(args.data)
    training_texts = [row["text"] for row in training]
    training_labels = [row["label"] for row in training]
    model = train_naive_bayes(training_texts, training_labels)
    classifier = TrainedNaiveBayesClassifier.from_model(model)
    dev = _read_jsonl(DEV_SET_PATH)
    accuracy, confusion = _accuracy(classifier, dev)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.model.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"method: {TRAINED_MODEL_METHOD}")
    print(f"training examples: {len(training)}")
    print(f"development examples: {len(dev)}")
    print(f"dev accuracy: {accuracy:.4f} ({round(accuracy * len(dev))}/{len(dev)})")
    print("confusion matrix (rows = truth, columns = predicted):")
    print(" " * 16 + " ".join(f"{label:>12}" for label in LABELS))
    for actual in LABELS:
        print(f"{actual:>16} " + " ".join(f"{confusion[actual][guess]:>12}" for guess in LABELS))
    print(f"trained model saved to {args.model}")
    if accuracy < args.minimum_accuracy:
        print(
            f"FAIL: dev accuracy {accuracy:.1%} is below the requested "
            f"{args.minimum_accuracy:.1%} target."
        )
        return 1
    print(
        "PASS: dev accuracy meets the requested threshold. This small dev set is "
        "a validation check, not a generalization benchmark."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
