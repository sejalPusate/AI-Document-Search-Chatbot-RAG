import pytest

from evaluation.dataset import load_dataset
from evaluation.metrics import render_summary, score, summarize


def test_fifth_included_sixth_excluded_and_duplicates_count_once():
    a, b, other = ("a", 1), ("a", 2), ("b", 1)
    assert score({a, b}, [other] * 4 + [a, b]) == {
        "recall": 0.5, "reciprocal_rank": 0.2, "complete": False}
    assert score({a, b}, [a, a])["recall"] == 0.5
    assert score({a, b}, [other, b, a]) == {
        "recall": 1, "reciprocal_rank": 0.5, "complete": True}
    assert score({b}, [a]) == {"recall": 0, "reciprocal_rank": 0, "complete": False}


def test_macro_average_and_unsupported_queries():
    a, b = ("a", 1), ("b", 1)
    assert score(set(), [a]) is None
    rows = [{"latency_ms": 5, "score": score({a}, [a])},
            {"latency_ms": 3, "score": score({a, b}, [a])},
            {"latency_ms": 9, "score": None}]
    assert summarize(rows) == {"queries": 3, "answerable": 2, "recall": 0.75,
                               "reciprocal_rank": 1, "complete": 0.5, "p50_ms": 5, "p95_ms": 9}


def test_nearest_rank_percentiles():
    result = summarize([{"score": None, "latency_ms": i} for i in range(32, 0, -1)])
    assert result["p50_ms"] == 16 and result["p95_ms"] == 31
    assert result["recall"] is result["reciprocal_rank"] is result["complete"] is None


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset.json"):
        load_dataset(tmp_path / "absent.json")


def test_report_excludes_private_fields_even_for_misses():
    row = {"latency_ms": 1, "score": score({("a", 1)}, []), "question": "PRIVATE"}
    report = render_summary({"all": summarize([row]), "PRIVATE": summarize([row])})
    assert "PRIVATE" not in report
    assert "| all | 1 | 0.000 | 0.000 | 0.000 |" in report
