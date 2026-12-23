"""scikit-learn TF-IDF + LogisticRegression intent classifier for Phase 5."""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.router.models import Intent, RouteResult, RouterExample, load_router_dataset


class MLRouter:
    """Lightweight TF-IDF + LogisticRegression router trained on labeled intent examples."""

    method = "ml"

    def __init__(self, examples: list[RouterExample]) -> None:
        self._pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        lowercase=True,
                        min_df=1,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        alpha=0.5,
                        random_state=42,
                    ),
                ),
            ]
        )
        texts = [ex.text for ex in examples]
        labels = [ex.intent for ex in examples]
        self._pipeline.fit(texts, labels)
        self._classes: list[str] = list(self._pipeline.classes_)

    @classmethod
    def from_json(cls, train_path: Path) -> "MLRouter":
        return cls(load_router_dataset(train_path))

    def route(self, text: str) -> RouteResult:
        probs = self._pipeline.predict_proba([text])[0]
        scores = {label: round(float(prob), 4) for label, prob in zip(self._classes, probs, strict=True)}
        best_label = max(scores, key=lambda k: scores[k])
        intent: Intent = best_label  # type: ignore[assignment]
        return RouteResult(
            method="ml",
            intent=intent,
            confidence=scores[best_label],
            scores=scores,
        )
