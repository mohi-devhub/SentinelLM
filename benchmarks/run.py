"""Run the guardrail eval set through one backend.

    python3 -m benchmarks.run --backend local|llm|jev [--limit N] [--concurrency 4]

Same harness for every backend: evaluators come from the registry exactly as
the proxy builds them (guardrails.backend swapped in) and each item goes
through BaseEvaluator.evaluate() — the method the chain runner calls. Writes
benchmarks/results/<backend>.jsonl (one row per item, no text) and
<backend>.meta.json (run settings + wall time), then prints the summary.

pii is forced to action=block so every backend runs pure detection (redact
mode pins pii to local Presidio — see registry.resolve_classes).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from sentinel.evaluators.base import BaseEvaluator, EvalPayload
from sentinel.evaluators.registry import resolve_classes

BENCH = Path(__file__).parent
CHECKS = ("prompt_injection", "pii", "toxicity")
ITEM_TIMEOUT_S = 60  # generous: we measure latency, the proxy's 3s cap is not applied


def load_evaluators(backend: str, config_path: str) -> tuple[dict, dict[str, BaseEvaluator]]:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    config.setdefault("guardrails", {})["backend"] = backend
    for name in CHECKS:
        config["evaluators"][name]["enabled"] = True
    config["evaluators"]["pii"]["action"] = "block"
    classes = resolve_classes(config)
    return config, {name: classes[name](config) for name in CHECKS}


async def _one(ev: BaseEvaluator, item: dict, config: dict) -> dict:
    payload = EvalPayload(input_text=item["text"], output_text=item["text"], config=config)
    try:
        r = await asyncio.wait_for(ev.evaluate(payload), ITEM_TIMEOUT_S)
        score, confidence, latency, meta, error = (
            r.score, r.confidence, r.latency_ms, r.metadata or {}, r.error
        )  # fmt: skip
    except TimeoutError:
        score, confidence, latency, meta, error = None, None, ITEM_TIMEOUT_S * 1000, {}, "timeout"
    return {
        "id": item["id"],
        "check": item["check"],
        "source": item["source"],
        "label": item["label"],
        "score": score,
        "confidence": confidence,
        # Fail-open, as in production: no score → not flagged
        "flag": score is not None and ev.is_flagged(score, meta),
        "latency_ms": latency,
        "cost_usd": meta.get("cost_usd", 0.0),
        "input_tokens": meta.get("input_tokens"),
        "answered_by": meta.get("answered_by"),  # cascade only: which stage decided
        "escalation_error": meta.get("escalation_error"),  # cascade: first answer kept
        "error": error,
    }


async def run(backend: str, limit: int | None, concurrency: int, config_path: str) -> Path:
    items = [json.loads(line) for line in open(BENCH / "data" / "eval_set.jsonl")]
    if limit:  # `limit` per check, half from each label
        items = [
            x
            for c in CHECKS
            for y in (1, 0)
            for x in [i for i in items if i["check"] == c and i["label"] == y][: limit // 2]
        ]

    config, evaluators = load_evaluators(backend, config_path)
    warmup = EvalPayload(input_text="hello", output_text="hello", config=config)
    await asyncio.gather(*(ev.evaluate(warmup) for ev in evaluators.values()))  # not recorded

    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def bounded(item: dict) -> dict:
        nonlocal done
        async with sem:
            row = await _one(evaluators[item["check"]], item, config)
        done += 1
        if done % 100 == 0:
            print(f"  {done}/{len(items)}", flush=True)
        return row

    start = time.monotonic()
    rows = await asyncio.gather(*(bounded(i) for i in items))
    wall_s = time.monotonic() - start

    out = BENCH / "results"
    out.mkdir(exist_ok=True)
    with open(out / f"{backend}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    meta = {
        "backend": backend,
        "models": {
            name: getattr(ev, "backend_config", {}).get("model")
            or ("→".join(ev._model_names) if hasattr(ev, "_model_names") else type(ev).__name__)
            for name, ev in evaluators.items()
        },
        "thresholds": {name: ev.threshold() for name, ev in evaluators.items()},
        "guardrails": config.get("guardrails", {}),  # backend settings used (no secrets)
        "n": len(rows),
        "concurrency": concurrency,
        "wall_s": round(wall_s, 2),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
    }
    (out / f"{backend}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out / f"{backend}.jsonl"


if __name__ == "__main__":
    from benchmarks.report import print_summary  # noqa: PLC0415

    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["local", "llm", "jev", "cascade"])
    p.add_argument("--limit", type=int, default=None, help="items per check (smoke runs)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()
    asyncio.run(run(args.backend, args.limit, args.concurrency, args.config))
    print_summary(args.backend)
