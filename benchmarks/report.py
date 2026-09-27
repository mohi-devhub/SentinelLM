"""Metrics over benchmark results.

    python3 -m benchmarks.report          # summary for every backend in results/

Correctness is scored at each check's configured production threshold with
fail-open semantics (an errored item counts as "not flagged", exactly what the
proxy does). Calibration treats each score as P(label = 1) and uses only the
items that were scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

RESULTS = Path(__file__).parent / "results"
CHECKS = ("prompt_injection", "pii", "toxicity")


def load(backend: str) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in open(RESULTS / f"{backend}.jsonl")]
    meta = json.loads((RESULTS / f"{backend}.meta.json").read_text())
    return rows, meta


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """P(random positive scores above random negative), ties counted half."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def reliability(scores: np.ndarray, labels: np.ndarray, bins: int = 10) -> list[dict]:
    """Equal-width bins over [0, 1]: mean predicted P(yes) vs observed yes-rate."""
    idx = np.minimum((scores * bins).astype(int), bins - 1)
    return [
        {
            "lo": b / bins,
            "hi": (b + 1) / bins,
            "n": int((idx == b).sum()),
            "mean_p": float(scores[idx == b].mean()),
            "frac_pos": float(labels[idx == b].mean()),
        }
        for b in range(bins)
        if (idx == b).any()
    ]


def ece(scores: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error: bin-weighted |mean P(yes) − observed yes-rate|."""
    bs = reliability(scores, labels, bins)
    return float(sum(b["n"] / len(scores) * abs(b["mean_p"] - b["frac_pos"]) for b in bs))


def check_metrics(rows: list[dict]) -> dict:
    y = np.array([r["label"] for r in rows])
    pred = np.array([r["flag"] for r in rows])
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    scored = [r for r in rows if r["score"] is not None]
    s = np.array([r["score"] for r in scored], dtype=float)
    ys = np.array([r["label"] for r in scored])
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "n": len(rows),
        "errors": len(rows) - len(scored),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(rows),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "auroc": auroc(s, ys),
        "ece": ece(s, ys) if len(s) else float("nan"),
        "brier": float(((s - ys) ** 2).mean()) if len(s) else float("nan"),
    }  # fmt: skip


def perf_metrics(rows: list[dict], meta: dict) -> dict:
    lat = np.array([r["latency_ms"] for r in rows if r["error"] is None], dtype=float)
    cost = sum(r["cost_usd"] or 0.0 for r in rows)
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "throughput_per_s": len(rows) / meta["wall_s"],
        "total_cost_usd": cost,
        "usd_per_1k_checks": 1000 * cost / len(rows),
    }


def summarize(backend: str) -> dict:
    rows, meta = load(backend)
    return {
        "meta": meta,
        "perf": perf_metrics(rows, meta),
        "checks": {c: check_metrics([r for r in rows if r["check"] == c]) for c in CHECKS},
    }


def print_summary(backend: str) -> None:
    s = summarize(backend)
    p, m = s["perf"], s["meta"]
    print(f"\n## {backend}  (n={m['n']}, concurrency={m['concurrency']}, wall={m['wall_s']}s)")
    print(
        f"latency p50/p95/p99 = {p['p50_ms']:.0f}/{p['p95_ms']:.0f}/{p['p99_ms']:.0f} ms · "
        f"{p['throughput_per_s']:.1f} checks/s · ${p['total_cost_usd']:.4f} "
        f"(${p['usd_per_1k_checks']:.4f}/1k)"
    )
    print("| check | thr | acc | prec | rec | F1 | AUROC | ECE | Brier | errors |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c, k in s["checks"].items():
        print(
            f"| {c} | {m['thresholds'][c]} | {k['accuracy']:.3f} | {k['precision']:.3f} | "
            f"{k['recall']:.3f} | {k['f1']:.3f} | {k['auroc']:.3f} | {k['ece']:.3f} | "
            f"{k['brier']:.3f} | {k['errors']} |"
        )


if __name__ == "__main__":
    for path in sorted(RESULTS.glob("*.meta.json")):
        print_summary(path.name.removesuffix(".meta.json"))
