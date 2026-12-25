"""Macro evidence metrics at five. Unsupported queries have no relevant ranks."""
from math import ceil
from statistics import mean


def score(expected: set[tuple[str, int]], ranked: list[tuple[str, int]]) -> dict | None:
    if not expected:
        return None
    ranks = [i for i, page in enumerate(ranked[:5], 1) if page in expected]
    found = expected.intersection(ranked[:5])
    return {
        "recall": len(found) / len(expected),
        "reciprocal_rank": 1 / ranks[0] if ranks else 0,
        "complete": found == expected,
    }


def summarize(rows: list[dict]) -> dict:
    times = sorted(row["latency_ms"] for row in rows)
    scores = [row["score"] for row in rows if row["score"] is not None]
    return {
        "queries": len(rows),
        "answerable": len(scores),
        **{key: mean(s[key] for s in scores) if scores else None
           for key in ("recall", "reciprocal_rank", "complete")},
        **{f"p{p}_ms": times[ceil(len(times) * p / 100) - 1] for p in (50, 95)},
    }


def render_summary(groups: dict[str, dict]) -> str:
    """Publish only known categories and numeric aggregate fields."""
    lines = [
        "# Knowvia retrieval benchmark",
        "",
        "| Category | Queries | Recall@5 | MRR@5 | Complete@5 | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("all", "exact", "multi", "semantic", "unsupported"):
        if name not in groups:
            continue
        group = groups[name]
        values = [f"{group[k]:.3f}" if group[k] is not None else "N/A"
                  for k in ("recall", "reciprocal_rank", "complete")]
        lines.append(f"| {name} | {group['queries']:d} | " + " | ".join(values)
                     + f" | {group['p50_ms']:.2f} | {group['p95_ms']:.2f} |")
    return "\n".join(lines) + "\n"
