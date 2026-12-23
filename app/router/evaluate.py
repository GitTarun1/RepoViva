"""Compare RuleBasedRouter vs MLRouter on a held-out test set (no training leakage)."""

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from app.router.ml_classifier import MLRouter
from app.router.models import INTENTS, RouterExample, load_router_dataset
from app.router.rule_based import RuleBasedRouter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "eval_data" / "router_train.json"
DEFAULT_TEST_PATH = PROJECT_ROOT / "eval_data" / "router_test.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "eval_data" / "router_eval_report.json"


def _evaluate_one(router, test_examples: list[RouterExample]) -> dict:
    y_true = [ex.intent for ex in test_examples]
    y_pred = [router.route(ex.text).intent for ex in test_examples]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(INTENTS), average="macro", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=list(INTENTS), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(INTENTS)).tolist()
    misclassified = [
        {"text": ex.text, "expected": ex.intent, "predicted": pred}
        for ex, pred in zip(test_examples, y_pred, strict=True)
        if ex.intent != pred
    ]
    return {
        "method": router.method,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "labels": list(INTENTS),
        "confusion_matrix": cm,
        "per_intent": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in INTENTS
        },
        "misclassified": misclassified,
    }


def compare_routers(
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
) -> dict:
    """Train MLRouter on train_path and evaluate both routers strictly on test_path."""
    train_examples = load_router_dataset(train_path)
    test_examples = load_router_dataset(test_path)

    # Guarantee zero exact-text leakage between train and test splits.
    overlap = {e.text.strip().lower() for e in train_examples} & {e.text.strip().lower() for e in test_examples}
    if overlap:
        raise ValueError(f"Train/test leakage detected ({len(overlap)} overlapping examples).")

    rule_metrics = _evaluate_one(RuleBasedRouter(), test_examples)
    ml_metrics = _evaluate_one(MLRouter(train_examples), test_examples)

    # Pick higher macro-F1; break exact ties by higher accuracy, then simpler rule router.
    if (ml_metrics["macro_f1"], ml_metrics["accuracy"]) > (
        rule_metrics["macro_f1"],
        rule_metrics["accuracy"],
    ):
        winner = "ml"
    else:
        winner = "rule"

    return {
        "train_size": len(train_examples),
        "test_size": len(test_examples),
        "winner": winner,
        "rule": rule_metrics,
        "ml": ml_metrics,
    }


if __name__ == "__main__":
    result = compare_routers()
    DEFAULT_REPORT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
