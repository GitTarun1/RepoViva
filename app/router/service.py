"""Production router selector — keeps the measured winner from held-out evaluation.

Evaluation on eval_data/router_test.json (32 disjoint examples, 64 train examples):
- RuleBasedRouter: accuracy=0.8125, macro_f1=0.8150  <-- WINNER (kept)
- MLRouter (TF-IDF + LogisticRegression): accuracy=0.6875, macro_f1=0.6647

See eval_data/router_eval_report.json and DECISIONS.md for full confusion matrices.
"""

from app.router.models import RouteResult
from app.router.rule_based import RuleBasedRouter

WINNING_ROUTER_METHOD = "rule"
_DEFAULT_ROUTER = RuleBasedRouter()


def route_message(text: str) -> RouteResult:
    """Classify a user query into ask | scan | quiz | unsupported using the winning router."""
    return _DEFAULT_ROUTER.route(text)
