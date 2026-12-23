"""Unit tests for Phase 5 rule-based vs ML routers and held-out evaluation."""

from app.router.evaluate import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH, compare_routers
from app.router.models import load_router_dataset
from app.router.service import WINNING_ROUTER_METHOD, route_message


def test_router_train_and_test_splits_are_disjoint():
    train = load_router_dataset(DEFAULT_TRAIN_PATH)
    test = load_router_dataset(DEFAULT_TEST_PATH)
    assert len(train) == 64
    assert len(test) == 32
    overlap = {e.text.strip().lower() for e in train} & {e.text.strip().lower() for e in test}
    assert overlap == set()


def test_compare_routers_selects_real_higher_scoring_winner():
    report = compare_routers()
    assert report["winner"] in ("rule", "ml")
    rule_score = (report["rule"]["macro_f1"], report["rule"]["accuracy"])
    ml_score = (report["ml"]["macro_f1"], report["ml"]["accuracy"])
    expected_winner = "ml" if ml_score > rule_score else "rule"
    assert report["winner"] == expected_winner
    assert WINNING_ROUTER_METHOD == report["winner"]


def test_winning_router_classifies_common_requests():
    assert route_message("Scan this repo for hardcoded secrets").intent == "scan"
    assert route_message("Generate 5 MCQ quiz questions on auth.py").intent == "quiz"
    assert route_message("Explain how compute_tax works").intent == "ask"
    assert route_message("What is the weather in Hyderabad today?").intent == "unsupported"
