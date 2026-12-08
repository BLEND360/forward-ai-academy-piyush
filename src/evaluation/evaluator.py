"""Evaluation framework for the news filtering agent."""

import asyncio
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.agents.news_filter_agent import NewsFilterAgent

logger = logging.getLogger(__name__)

SWEEP_THRESHOLDS = (4, 5, 6, 7, 8)


def compute_metrics(pairs: Iterable[tuple]) -> Dict[str, Any]:
    """Accuracy / precision / recall / F1 from (expected, predicted) pairs."""
    pairs = list(pairs)
    tp = sum(1 for e, p in pairs if e and p)
    fp = sum(1 for e, p in pairs if not e and p)
    fn = sum(1 for e, p in pairs if e and not p)
    tn = sum(1 for e, p in pairs if not e and not p)
    total = len(pairs)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "correct": tp + tn,
        "total": total,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


class FilterEvaluator:
    """
    Evaluates the news filtering agent against a hand-labelled golden dataset.

    Reports:
    - accuracy, precision, recall, F1 and the confusion matrix
    - mean absolute error between the model's score and the labelled score
    - a breakdown by case difficulty
    - a threshold sweep (re-using the same model scores, no extra LLM calls)
    - every miss with the model's reasoning, for error analysis
    """

    def __init__(
        self,
        golden_dataset_path: str,
        agent: Optional[NewsFilterAgent] = None,
        relevance_threshold: Optional[int] = None,
    ):
        self.golden_dataset_path = Path(golden_dataset_path)
        self.agent = agent or NewsFilterAgent()
        self.relevance_threshold = (
            relevance_threshold if relevance_threshold is not None else self.agent.relevance_threshold
        )

    def load_cases(self) -> List[Dict[str, Any]]:
        with open(self.golden_dataset_path, encoding="utf-8") as f:
            dataset = json.load(f)
        cases = dataset["test_cases"]
        for case in cases:
            for key in ("id", "title", "summary", "expected_relevant"):
                if key not in case:
                    raise ValueError(f"test case {case.get('id', '?')} is missing '{key}'")
        return cases

    def _predict(self, judgment: Dict[str, Any], threshold: int) -> bool:
        return bool(judgment["relevant"]) and judgment["relevance_score"] >= threshold

    async def evaluate(self) -> Dict[str, Any]:
        """Run the agent on every case (concurrently) and score it."""
        test_cases = self.load_cases()
        logger.info("Evaluating on %d test cases", len(test_cases))

        judgments = await asyncio.gather(
            *(
                self.agent._judge_relevance({"title": c["title"], "summary": c["summary"]})
                for c in test_cases
            )
        )

        results = []
        for case, judgment in zip(test_cases, judgments):
            predicted = self._predict(judgment, self.relevance_threshold)
            expected = case["expected_relevant"]
            results.append(
                {
                    "test_case_id": case["id"],
                    "title": case["title"],
                    "difficulty": case.get("difficulty", "unknown"),
                    "label_reason": case.get("reason", ""),
                    "expected": expected,
                    "expected_score": case.get("expected_score"),
                    "predicted": predicted,
                    "model_relevant": bool(judgment["relevant"]),
                    "correct": predicted == expected,
                    "score": judgment["relevance_score"],
                    "reasoning": judgment["reasoning"],
                    "error": bool(judgment.get("error")),
                }
            )
            logger.debug("[%s] expected=%s predicted=%s", case["id"], expected, predicted)

        return {
            "results": results,
            "metrics": self._calculate_metrics(results),
            "by_difficulty": self._by_difficulty(results),
            "threshold_sweep": self._threshold_sweep(results),
            "score_mae": self._score_mae(results),
            "judge_errors": sum(1 for r in results if r["error"]),
            "threshold": self.relevance_threshold,
            "test_cases": len(test_cases),
        }

    def _calculate_metrics(self, results: List[Dict]) -> Dict[str, Any]:
        return compute_metrics((r["expected"], r["predicted"]) for r in results)

    def _by_difficulty(self, results: List[Dict]) -> Dict[str, Dict[str, Any]]:
        groups: Dict[str, List[Dict]] = defaultdict(list)
        for r in results:
            groups[r["difficulty"]].append(r)
        return {name: self._calculate_metrics(rs) for name, rs in sorted(groups.items())}

    def _threshold_sweep(self, results: List[Dict]) -> List[Dict[str, Any]]:
        sweep = []
        for threshold in SWEEP_THRESHOLDS:
            pairs = [(r["expected"], r["model_relevant"] and r["score"] >= threshold) for r in results]
            sweep.append({"threshold": threshold, **compute_metrics(pairs)})
        return sweep

    @staticmethod
    def _score_mae(results: List[Dict]) -> Optional[float]:
        diffs = [
            abs(r["score"] - r["expected_score"])
            for r in results
            if r["expected_score"] is not None and not r["error"]
        ]
        return sum(diffs) / len(diffs) if diffs else None

    async def save_report(self, evaluation: Dict[str, Any], output_path: str):
        """Write the evaluation report as markdown."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(render_report(evaluation, self.agent.model), encoding="utf-8")
        logger.info("Evaluation report saved to %s", output_path)


def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_report(evaluation: Dict[str, Any], model: Optional[str] = None) -> str:
    m = evaluation["metrics"]
    c = m["confusion"]
    results = evaluation["results"]
    lines: List[str] = ["# News Filter Agent - Evaluation Report", ""]

    if model:
        lines += [f"**Model:** `{model}`  ", f"**Decision threshold:** {evaluation['threshold']}", ""]

    lines += [
        "## Overall Metrics",
        "",
        f"- **Accuracy:** {_pct(m['accuracy'])}",
        f"- **Precision:** {_pct(m['precision'])}",
        f"- **Recall:** {_pct(m['recall'])}",
        f"- **F1 Score:** {m['f1_score']:.3f}",
        f"- **Test Cases:** {m['correct']}/{m['total']} correct",
        f"- **Judge errors (unparseable/failed LLM calls):** {evaluation['judge_errors']}",
    ]
    if evaluation.get("score_mae") is not None:
        lines.append(f"- **Score MAE vs. labelled score:** {evaluation['score_mae']:.2f} points (0-10 scale)")

    lines += [
        "",
        "## Confusion Matrix",
        "",
        "| | Predicted relevant | Predicted not relevant |",
        "|---|---|---|",
        f"| **Actually relevant** | {c['tp']} (TP) | {c['fn']} (FN) |",
        f"| **Actually not relevant** | {c['fp']} (FP) | {c['tn']} (TN) |",
        "",
        "## By Difficulty",
        "",
        "| Difficulty | Cases | Accuracy | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for name, dm in evaluation["by_difficulty"].items():
        lines.append(
            f"| {name} | {dm['total']} | {_pct(dm['accuracy'])} | {_pct(dm['precision'])} | {_pct(dm['recall'])} |"
        )

    lines += [
        "",
        "## Threshold Sweep",
        "",
        "Same model outputs, different cut-offs for `relevance_score` (no extra LLM calls).",
        "",
        "| Threshold | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for row in evaluation["threshold_sweep"]:
        marker = " ← current" if row["threshold"] == evaluation["threshold"] else ""
        lines.append(
            f"| {row['threshold']}{marker} | {_pct(row['accuracy'])} | {_pct(row['precision'])} | "
            f"{_pct(row['recall'])} | {row['f1_score']:.3f} |"
        )
    best = max(evaluation["threshold_sweep"], key=lambda r: (r["f1_score"], -abs(r["threshold"] - evaluation["threshold"])))
    lines += ["", f"Best F1 in the sweep: threshold **{best['threshold']}** (F1 {best['f1_score']:.3f})."]

    misses = [r for r in results if not r["correct"]]
    lines += ["", "## Error Analysis", ""]
    if not misses:
        lines.append("No misclassifications on this dataset.")
    for kind, title in (("fp", "False positives (kept but should be dropped)"), ("fn", "False negatives (dropped but relevant)")):
        group = [r for r in misses if (r["predicted"] and not r["expected"]) == (kind == "fp")]
        if not group:
            continue
        lines += [f"### {title}", ""]
        for r in group:
            lines += [
                f"- **[{r['test_case_id']}] {r['title']}** ({r['difficulty']}): model score {r['score']}"
                f"{'' if r['expected_score'] is None else f', labelled {r['expected_score']}'}",
                f"  - Label reason: {r['label_reason']}",
                f"  - Model reasoning: {r['reasoning']}",
            ]
        lines.append("")

    lines += [
        "## Limitations",
        "",
        f"- {m['total']} hand-labelled cases from one annotator; one miss moves accuracy by {_pct(1 / m['total']) if m['total'] else 'n/a'}.",
        "- The model sees only the title and a short summary, like the production filter.",
        "- Each case is judged once; LLM output is not deterministic, so re-runs can differ.",
        "- 'hard' cases are genuinely borderline; disagreement there may reflect the labelling rule, not a model bug.",
        "",
        "## Test Results",
        "",
    ]
    for r in results:
        status = "✅ PASS" if r["correct"] else "❌ FAIL"
        lines += [
            f"### [{r['test_case_id']}] {status}",
            "",
            f"**Title:** {r['title']}",
            "",
            f"- Expected: {'Relevant' if r['expected'] else 'Not Relevant'}",
            f"- Predicted: {'Relevant' if r['predicted'] else 'Not Relevant'} (score: {r['score']})",
            f"- Reasoning: {r['reasoning']}",
            "",
            "---",
            "",
        ]
    return "\n".join(lines)


def _configure_litellm_env() -> None:
    """Normalize environment variables so BaseAgent can configure LiteLLM."""
    model = os.getenv("LITELLM_MODEL") or os.getenv("OPENAI_MODEL")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LITELLM_API_KEY")
    api_base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or os.getenv("LITELLM_API_BASE")

    if model and not os.getenv("LITELLM_MODEL"):
        os.environ["LITELLM_MODEL"] = model
    if api_key and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key
    if api_base and not os.getenv("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = api_base
    if not api_key and not api_base:
        raise ValueError(
            "Set OPENAI_API_KEY (or LITELLM_API_KEY), or provide OPENAI_BASE_URL/OPENAI_API_BASE/LITELLM_API_BASE"
        )


async def run_evaluation(
    dataset_path: str = "data/evaluation/golden_dataset.json",
    report_path: str = "data/evaluation/evaluation_report.md",
):
    """Run evaluation and save report."""
    _configure_litellm_env()

    evaluator = FilterEvaluator(dataset_path)
    evaluation = await evaluator.evaluate()
    m = evaluation["metrics"]
    logger.info(
        "Accuracy %s | Precision %s | Recall %s | F1 %.3f",
        _pct(m["accuracy"]),
        _pct(m["precision"]),
        _pct(m["recall"]),
        m["f1_score"],
    )

    await evaluator.save_report(evaluation, report_path)
    return evaluation


if __name__ == "__main__":
    from src.utils.logging_config import configure_logging

    load_dotenv()
    configure_logging()
    asyncio.run(run_evaluation())
