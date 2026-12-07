import argparse
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


def _load_run(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _top_domain_concentration(results: list[dict], *, top_n: int) -> int:
    domains = [item.get("domain", "") for item in results[:top_n] if item.get("domain")]
    if not domains:
        return 0
    return Counter(domains).most_common(1)[0][1]


def _count_expected_domain_hits(results: list[dict], expected_domains: list[str], *, top_n: int) -> int:
    if not expected_domains:
        return 0
    hits = 0
    for item in results[:top_n]:
        domain = item.get("domain", "")
        if any(domain == expected or domain.endswith(f".{expected}") for expected in expected_domains):
            hits += 1
    return hits


def _has_page_evidence(item: dict) -> bool:
    return bool(item.get("scraped") and (
        item.get("content") or any(passage.get("text") for passage in item.get("passages", []))
    ))


def _url_key(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return (parts.hostname or "").removeprefix("www."), parts.path.rstrip("/")


def _usefulness_score(results: list[dict], judgments: dict, *, top_n: int) -> int:
    subset = results[:top_n]
    if expected_urls := judgments.get("expected_urls"):
        expected = {_url_key(url) for url in expected_urls}
        hits = sum(_url_key(item.get("url", "")) in expected for item in subset)
    elif expected_domains := judgments.get("expected_domains"):
        hits = _count_expected_domain_hits(subset, expected_domains, top_n=top_n)
    else:
        hits = sum(_has_page_evidence(item) for item in subset)
    return min(2, hits)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * percentile) - 1]


def _query_summary(row: dict) -> dict:
    response = row["response"]
    results = response.get("results", [])
    meta = response.get("meta", {})
    judgments = row.get("judgments", {})
    expected_domains = judgments.get("expected_domains", [])
    top3_usefulness = _usefulness_score(results, judgments, top_n=3)
    top5_usefulness = _usefulness_score(results, judgments, top_n=5)
    scraped = sum(1 for item in results if item.get("scraped"))
    steps = meta.get("retrieval_steps", [])
    return {
        "id": row["id"],
        "query": row["query"],
        "variant": row.get("variant", "primary"),
        "repetition": row.get("repetition", 1),
        "error": row.get("error"),
        "response_bytes": row.get("response_bytes", 0),
        "markdown_bytes": row.get("markdown_bytes", 0),
        "fallback_attempted": sum(bool(step.get("engines")) for step in steps) > 1
        or (meta.get("search_backend") != "searxng" and any(step.get("provider") == "searxng" for step in steps)),
        "results_returned": len(results),
        "scraped_results": scraped,
        "degraded": bool(meta.get("degraded")),
        "warnings": len(meta.get("warnings", [])),
        "latency_ms_total": row.get("latency_ms", meta.get("timings_ms", {}).get("total", 0)),
        "top_domain_concentration_3": _top_domain_concentration(results, top_n=3),
        "top_domain_concentration_5": _top_domain_concentration(results, top_n=5),
        "expected_domain_hits_3": _count_expected_domain_hits(results, expected_domains, top_n=3),
        "expected_domain_hits_5": _count_expected_domain_hits(results, expected_domains, top_n=5),
        "freshness_sensitive": bool(judgments.get("freshness_sensitive", False)),
        "top3_usefulness_score": top3_usefulness,
        "top5_usefulness_score": top5_usefulness,
        "top10_usefulness_score": _usefulness_score(results, judgments, top_n=10),
        "top10_usefulness_target": judgments.get("top10_usefulness_target"),
        "dated_results": meta.get("date_filter", {}).get("eligible", 0) if meta.get("date_filter") else 0,
        "top3_usefulness_target": judgments.get("top3_usefulness_target"),
        "top5_usefulness_target": judgments.get("top5_usefulness_target"),
        "top3_target_met": (
            judgments.get("top3_usefulness_target") is not None
            and top3_usefulness >= judgments["top3_usefulness_target"]
        ),
        "top5_target_met": (
            judgments.get("top5_usefulness_target") is not None
            and top5_usefulness >= judgments["top5_usefulness_target"]
        ),
    }


def _aggregate(summaries: list[dict]) -> dict:
    count = len(summaries)
    if not count:
        return {}
    latencies = [item["latency_ms_total"] for item in summaries]
    return {
        "queries": count,
        "failed_queries": sum(bool(item["error"]) for item in summaries),
        "empty_queries": sum(not item["results_returned"] for item in summaries),
        "fallback_attempts": sum(item["fallback_attempted"] for item in summaries),
        "p50_latency_ms": _percentile(latencies, 0.5),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "avg_response_bytes": round(sum(item["response_bytes"] for item in summaries) / count),
        "avg_markdown_bytes": round(sum(item["markdown_bytes"] for item in summaries) / count),
        "avg_top10_usefulness_score": round(sum(item["top10_usefulness_score"] for item in summaries) / count, 2),
        "top10_targets_met": sum(
            item["top10_usefulness_target"] is not None
            and item["top10_usefulness_score"] >= item["top10_usefulness_target"]
            for item in summaries
        ),
        "avg_latency_ms_total": round(sum(item["latency_ms_total"] for item in summaries) / count, 2),
        "avg_results_returned": round(sum(item["results_returned"] for item in summaries) / count, 2),
        "avg_scraped_results": round(sum(item["scraped_results"] for item in summaries) / count, 2),
        "degraded_queries": sum(1 for item in summaries if item["degraded"]),
        "avg_top_domain_concentration_3": round(
            sum(item["top_domain_concentration_3"] for item in summaries) / count, 2
        ),
        "avg_top_domain_concentration_5": round(
            sum(item["top_domain_concentration_5"] for item in summaries) / count, 2
        ),
        "avg_expected_domain_hits_3": round(sum(item["expected_domain_hits_3"] for item in summaries) / count, 2),
        "avg_expected_domain_hits_5": round(sum(item["expected_domain_hits_5"] for item in summaries) / count, 2),
        "avg_top3_usefulness_score": round(sum(item["top3_usefulness_score"] for item in summaries) / count, 2),
        "avg_top5_usefulness_score": round(sum(item["top5_usefulness_score"] for item in summaries) / count, 2),
        "top3_targets_met": sum(1 for item in summaries if item["top3_target_met"]),
        "top5_targets_met": sum(1 for item in summaries if item["top5_target_met"]),
        "freshness_sensitive_queries": sum(1 for item in summaries if item["freshness_sensitive"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an evaluation run from eval/run_eval.py output.")
    parser.add_argument("run_file", help="Path to a JSONL run file.")
    args = parser.parse_args()

    rows = _load_run(Path(args.run_file))
    summaries = [_query_summary(row) for row in rows]
    aggregate = _aggregate(summaries)

    variants = {
        variant: _aggregate([item for item in summaries if item["variant"] == variant])
        for variant in dict.fromkeys(item["variant"] for item in summaries)
    }
    print(json.dumps({"aggregate": aggregate, "variants": variants, "queries": summaries}, indent=2))


if __name__ == "__main__":
    main()
