"""Tune per-backend thresholds and the cascade band on held-out data → THRESHOLDS.md.

    python3 -m benchmarks.tune

Each check's 300 items are split 50/50 (stratified by label, fixed seed) into a
tune half and a test half. Everything is chosen on the tune half and reported
on the test half only, so the numbers are out-of-sample:

1. Per backend and check: the threshold that maximises F1 on the tune half,
   scored on the test half beside the production threshold.
2. Cascade: with those thresholds, the smallest `escalate_within` whose mean
   tune-half F1 is within 0.005 of the best, simulated from the per-item llm
   and jev results (both backends scored every item).
3. If benchmarks/results/cascade.jsonl is a run of the threshold-centred
   cascade, its live decisions on the test half.

No API calls — reads benchmarks/results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from benchmarks.report import CHECKS, load

BENCH = Path(__file__).parent
TUNED = ("local", "llm", "jev")
SEED = 7
# 0.05 steps, plus the top end where the saturated local injection model lives
GRID = np.round(np.concatenate([np.arange(0.05, 1.0, 0.05), [0.99, 0.995, 0.998, 0.999]]), 3)
WITHIN_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)


def split(ids: list[str], labels: dict[str, int]) -> tuple[list[str], list[str]]:
    """Stratified 50/50 tune/test split of `ids`, deterministic."""
    rng = np.random.default_rng(SEED)
    tune: set[str] = set()
    for y in (0, 1):
        group = sorted(i for i in ids if labels[i] == y)
        tune |= set(rng.permutation(group)[: len(group) // 2])
    return sorted(tune), sorted(set(ids) - tune)


def f1_pred(pred: np.ndarray, labels: np.ndarray) -> float:
    tp = (pred & (labels == 1)).sum()
    return float(2 * tp / (2 * tp + (pred & (labels == 0)).sum() + (~pred & (labels == 1)).sum()))


def f1(scores: np.ndarray, labels: np.ndarray, thr: float) -> float:
    return f1_pred(scores >= thr, labels)


def _cascade_sim(rows: dict, ids: list[str], labels: dict, check: str, th: dict, within: float):
    """Simulated cascade decisions for `ids`: (pred, escalated, cost)."""
    pj = np.array([rows["jev"][i]["score"] or 0.0 for i in ids])
    pl = np.array([rows["llm"][i]["score"] or 0.0 for i in ids])
    esc = np.abs(pj - th["jev"][check]) < within
    pred = np.where(esc, pl >= th["llm"][check], pj >= th["jev"][check])
    cost = sum(
        rows["jev"][i]["cost_usd"] + (rows["llm"][i]["cost_usd"] if e else 0.0)
        for i, e in zip(ids, esc, strict=True)
    )
    return pred, esc, cost


def tune() -> dict:
    rows = {b: {r["id"]: r for r in load(b)[0]} for b in TUNED}
    with open("config.yaml") as f:
        evaluators = yaml.safe_load(f)["evaluators"]
    prod = {c: evaluators[c]["threshold"] for c in CHECKS}
    splits = {}
    for check in CHECKS:
        ids = [i for i, r in rows["jev"].items() if r["check"] == check]
        labels = {i: rows["jev"][i]["label"] for i in ids}
        splits[check] = (labels, *split(ids, labels))

    # 1. thresholds
    thresholds: dict = {}
    for b in TUNED:
        for check, (labels, tune_ids, test_ids) in splits.items():

            def arr(ids: list[str], b: str = b, labels: dict = labels) -> tuple:
                s = np.array([rows[b][i]["score"] or 0.0 for i in ids])  # fail-open → 0
                return s, np.array([labels[i] for i in ids])

            (s_tune, y_tune), (s_test, y_test) = arr(tune_ids), arr(test_ids)
            best = max(GRID, key=lambda t: (f1(s_tune, y_tune, t), -abs(t - 0.5)))
            thresholds.setdefault(b, {})[check] = {
                "production": prod[check],
                "tuned": float(best),
                "test_f1_production": f1(s_test, y_test, prod[check]),
                "test_f1_tuned": f1(s_test, y_test, best),
            }
    th = {b: {c: r["tuned"] for c, r in thresholds[b].items()} for b in ("llm", "jev")}

    # 2. cascade band, chosen on the tune half
    def mean_tune_f1(w: float) -> float:
        return float(np.mean([
            f1_pred(_cascade_sim(rows, t_ids, lab, c, th, w)[0], np.array([lab[i] for i in t_ids]))
            for c, (lab, t_ids, _) in splits.items()
        ]))  # fmt: skip

    scores = {w: mean_tune_f1(w) for w in WITHIN_GRID}
    within = min(w for w, s in scores.items() if s >= max(scores.values()) - 0.005)
    sim: dict = {"escalate_within": within, "tune_mean_f1_by_within": scores, "checks": {}}
    n = esc_n = cost = 0.0
    for c, (lab, _, test_ids) in splits.items():
        pred, esc, cst = _cascade_sim(rows, test_ids, lab, c, th, within)
        sim["checks"][c] = f1_pred(pred, np.array([lab[i] for i in test_ids]))
        n, esc_n, cost = n + len(test_ids), esc_n + esc.sum(), cost + cst
    sim.update(escalated=esc_n / n, usd_per_1k=1000 * cost / n)
    for b in ("llm", "jev"):  # single-backend cost on the same test items, for comparison
        test_ids = [i for _, _, t in splits.values() for i in t]
        sim[f"{b}_usd_per_1k"] = 1000 * sum(rows[b][i]["cost_usd"] for i in test_ids) / n

    # 3. live threshold-centred cascade, if present
    live = None
    path = BENCH / "results" / "cascade.jsonl"
    if path.exists():
        crows, cmeta = load("cascade")
        if "escalate_within" in cmeta.get("guardrails", {}).get("cascade", {}):
            by_id = {r["id"]: r for r in crows}
            live = {"escalate_within": cmeta["guardrails"]["cascade"]["escalate_within"]}
            test_rows = [by_id[i] for _, _, t in splits.values() for i in t]
            for c, (lab, _, test_ids) in splits.items():
                pred = np.array([by_id[i]["flag"] for i in test_ids])
                live[c] = f1_pred(pred, np.array([lab[i] for i in test_ids]))
            live["escalated"] = np.mean([r["answered_by"] not in (None, "jev") for r in test_rows])
            live["usd_per_1k"] = 1000 * sum(r["cost_usd"] for r in test_rows) / len(test_rows)
            lat = [r["latency_ms"] for r in test_rows if r["error"] is None]
            live["p50_ms"], live["p95_ms"] = (float(np.percentile(lat, q)) for q in (50, 95))
            live["errors"] = sum(r["error"] is not None for r in test_rows)
    return {"seed": SEED, "thresholds": thresholds, "cascade_sim": sim, "cascade_live": live}


def markdown(res: dict) -> str:
    t, sim, live = res["thresholds"], res["cascade_sim"], res["cascade_live"]
    md = [
        "# Per-backend thresholds and cascade band — tuned on held-out data",
        "",
        "_Generated by `python3 -m benchmarks.tune` — do not edit by hand._",
        "",
        f"Each check's 300 items are split 50/50 (stratified, seed {res['seed']}). Everything "
        "below is chosen on the **tune** half and reported on the **test** half (150 items per "
        "check), so the numbers are out-of-sample. Treat differences under ~0.02 F1 as noise.",
        "",
        "## 1. Thresholds",
        "",
        "| backend | check | production thr → test F1 | tuned thr → test F1 | Δ F1 |",
        "|---|---|---|---|---|",
    ]
    for b, checks in t.items():
        for c, r in checks.items():
            md.append(
                f"| {b} | {c} | {r['production']} → {r['test_f1_production']:.3f} | "
                f"**{r['tuned']}** → {r['test_f1_tuned']:.3f} | "
                f"{r['test_f1_tuned'] - r['test_f1_production']:+.3f} |"
            )
    md += [
        "",
        "## 2. Cascade (Jev → LLM judge) at the tuned thresholds",
        "",
        "A check is escalated when |P_jev − t_jev| < `escalate_within`; each stage then "
        "decides with its own tuned threshold. `escalate_within` is the smallest value whose "
        "mean tune-half F1 is within 0.005 of the best: "
        + ", ".join(f"±{w} → {s:.3f}" for w, s in sim["tune_mean_f1_by_within"].items())
        + f" ⇒ **±{sim['escalate_within']}**.",
        "",
        "| test half | " + " | ".join(CHECKS) + " | escalated | $ / 1k checks |",
        "|---|---|---|---|---|---|",
        "| LLM judge only (tuned) | "
        + " | ".join(f"{t['llm'][c]['test_f1_tuned']:.3f}" for c in CHECKS)
        + f" | — | ${sim['llm_usd_per_1k']:.3f} |",
        "| Jev only (tuned) | "
        + " | ".join(f"{t['jev'][c]['test_f1_tuned']:.3f}" for c in CHECKS)
        + f" | — | ${sim['jev_usd_per_1k']:.3f} |",
        f"| cascade ±{sim['escalate_within']}, simulated | "
        + " | ".join(f"{sim['checks'][c]:.3f}" for c in CHECKS)
        + f" | {sim['escalated']:.1%} | ${sim['usd_per_1k']:.3f} |",
    ]
    if live:
        md.append(
            f"| **cascade ±{live['escalate_within']}, live run** | "
            + " | ".join(f"**{live[c]:.3f}**" for c in CHECKS)
            + f" | {live['escalated']:.1%} | ${live['usd_per_1k']:.3f} |"
        )
        md += [
            "",
            f"Live cascade on the test half: p50 {live['p50_ms']:.0f} ms, p95 "
            f"{live['p95_ms']:.0f} ms, {live['errors']} errors.",
        ]
    md += [
        "",
        "## Suggested `config.yaml`",
        "",
        "```yaml",
        "guardrails:",
    ]
    for b in ("llm", "jev"):
        md.append(f"  {b}:\n    thresholds:")
        md += [f"      {c}: {r['tuned']}" for c, r in t[b].items()]
    md += [
        f"  cascade:\n    escalate_within: {sim['escalate_within']}",
        "```",
        "",
        "Local-model thresholds are reported above but not changed in `config.yaml`: `local` "
        "is the default backend, and changing its behaviour is a separate decision.",
        "",
        "F1 weighs missed attacks and false blocks equally. If false blocks cost you more "
        "than misses (or the reverse), tune for that trade-off instead, and re-validate on "
        "your own traffic (shadow mode logs every score).",
        "",
    ]
    return "\n".join(md)


def plot(res: dict, out: Path) -> None:
    """Held-out F1 per check (tuned thresholds) beside cost — the backend-choice chart."""
    from benchmarks.compare import MUTED, _bars, _finish, plt  # noqa: PLC0415

    t, sim, live = res["thresholds"], res["cascade_sim"], res["cascade_live"]
    series = ("llm", "jev", "cascade")
    cascade = live or sim["checks"]
    f1s = {c: {"llm": t["llm"][c]["test_f1_tuned"], "jev": t["jev"][c]["test_f1_tuned"],
               "cascade": cascade[c]} for c in CHECKS}  # fmt: skip
    cost = {"$ / 1k checks": {"llm": sim["llm_usd_per_1k"], "jev": sim["jev_usd_per_1k"],
                              "cascade": (live or sim)["usd_per_1k"]}}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
    _bars(axes[0], list(CHECKS), f1s, backends=series)
    axes[0].set_ylim(0, 1.15)  # bars start at zero; value labels carry the small gaps
    axes[0].set_ylabel("F1 on held-out test half", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    axes[0].set_title("Correctness with thresholds tuned per backend", loc="left", fontsize=10)
    _bars(axes[1], ["$ / 1k checks"], cost, fmt="${:.3f}", backends=series)
    axes[1].set_title("API cost per 1,000 checks (USD)", loc="left", fontsize=10)
    run = "live run" if live else "simulated"
    _finish(fig, f"Held-out comparison — cascade escalates {(live or sim)['escalated']:.0%} "
                 f"of checks ({run})", out)  # fmt: skip


if __name__ == "__main__":
    results = tune()
    plot(results, BENCH / "plots" / "tuned.png")
    out = BENCH / "results" / "thresholds.json"
    out.write_text(json.dumps(results, indent=2, default=float) + "\n")
    (BENCH / "THRESHOLDS.md").write_text(markdown(results))
    print(markdown(results))
