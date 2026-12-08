"""FilterEvaluator metrics, threshold sweep and report, with a scripted agent."""

import json

import pytest

from src.agents.news_filter_agent import NewsFilterAgent
from src.evaluation.evaluator import FilterEvaluator, compute_metrics, render_report


class ScriptedAgent(NewsFilterAgent):
    def __init__(self, judgments):
        super().__init__()
        self.judgments = judgments

    async def _judge_relevance(self, article):
        return self.judgments[article["title"]]


def j(relevant, score, reasoning="because", error=False):
    out = {"relevant": relevant, "relevance_score": score, "reasoning": reasoning, "key_topics": []}
    if error:
        out["error"] = True
    return out


CASES = [
    {"id": 1, "title": "A", "summary": "", "expected_relevant": True, "expected_score": 9, "difficulty": "easy"},
    {"id": 2, "title": "B", "summary": "", "expected_relevant": True, "expected_score": 6, "difficulty": "hard", "reason": "borderline"},
    {"id": 3, "title": "C", "summary": "", "expected_relevant": False, "expected_score": 1, "difficulty": "easy"},
    {"id": 4, "title": "D", "summary": "", "expected_relevant": False, "expected_score": 3, "difficulty": "hard"},
]

JUDGMENTS = {
    "A": j(True, 9),
    "B": j(True, 5, "only infrastructure"),  # FN at threshold 6, TP at 5
    "C": j(False, 1),
    "D": j(True, 7, "mentions AI"),  # FP
}


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"test_cases": CASES}))
    return path


@pytest.fixture
async def evaluation(dataset):
    return await FilterEvaluator(str(dataset), agent=ScriptedAgent(JUDGMENTS)).evaluate()


def test_compute_metrics_basic():
    m = compute_metrics([(True, True), (True, False), (False, True), (False, False)])
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1_score"] == 0.5
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_compute_metrics_handles_empty_and_no_positives():
    assert compute_metrics([])["accuracy"] == 0.0
    m = compute_metrics([(False, False)])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1_score"] == 0.0
    assert m["accuracy"] == 1.0


async def test_evaluate_scores_each_case(evaluation):
    m = evaluation["metrics"]
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert m["correct"] == 2 and m["total"] == 4
    assert [r["correct"] for r in evaluation["results"]] == [True, False, True, False]


async def test_evaluate_breaks_down_by_difficulty(evaluation):
    assert evaluation["by_difficulty"]["easy"]["accuracy"] == 1.0
    assert evaluation["by_difficulty"]["hard"]["accuracy"] == 0.0


async def test_threshold_sweep_reuses_scores(evaluation):
    sweep = {row["threshold"]: row for row in evaluation["threshold_sweep"]}
    assert sweep[5]["confusion"]["tp"] == 2  # B counts at threshold 5
    assert sweep[6]["confusion"]["tp"] == 1
    assert sweep[8]["confusion"]["fp"] == 0  # D (7) drops out


async def test_score_mae_ignores_errored_cases(dataset):
    judgments = dict(JUDGMENTS, C=j(False, 0, error=True))
    evaluation = await FilterEvaluator(str(dataset), agent=ScriptedAgent(judgments)).evaluate()
    # |9-9| + |5-6| + |7-3| over 3 non-error cases
    assert evaluation["score_mae"] == pytest.approx(5 / 3)
    assert evaluation["judge_errors"] == 1


async def test_report_contains_error_analysis(evaluation, tmp_path):
    out = tmp_path / "report.md"
    evaluator = FilterEvaluator.__new__(FilterEvaluator)
    evaluator.agent = ScriptedAgent(JUDGMENTS)
    await evaluator.save_report(evaluation, str(out))
    text = out.read_text()

    assert "## Confusion Matrix" in text
    assert "## Threshold Sweep" in text
    assert "False positives" in text and "[4] D" in text
    assert "False negatives" in text and "only infrastructure" in text
    assert "## Limitations" in text
    assert "4 hand-labelled cases" in text


def test_report_without_misses():
    results = [
        {"test_case_id": 1, "title": "A", "difficulty": "easy", "label_reason": "", "expected": True,
         "expected_score": 9, "predicted": True, "model_relevant": True, "correct": True, "score": 9,
         "reasoning": "r", "error": False}
    ]
    evaluation = {
        "results": results,
        "metrics": compute_metrics([(True, True)]),
        "by_difficulty": {"easy": compute_metrics([(True, True)])},
        "threshold_sweep": [{"threshold": 6, **compute_metrics([(True, True)])}],
        "score_mae": 0.0,
        "judge_errors": 0,
        "threshold": 6,
    }
    assert "No misclassifications" in render_report(evaluation)


def test_load_cases_rejects_incomplete_case(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"test_cases": [{"id": 1, "title": "x"}]}))
    with pytest.raises(ValueError, match="summary"):
        FilterEvaluator(str(path), agent=ScriptedAgent({})).load_cases()


def test_shipped_golden_dataset_is_valid_and_balanced():
    evaluator = FilterEvaluator("data/evaluation/golden_dataset.json", agent=ScriptedAgent({}))
    cases = evaluator.load_cases()
    assert len(cases) >= 20
    assert len({c["id"] for c in cases}) == len(cases)
    relevant = sum(c["expected_relevant"] for c in cases)
    assert 0.3 < relevant / len(cases) < 0.7
    assert any(c.get("difficulty") == "hard" for c in cases)
