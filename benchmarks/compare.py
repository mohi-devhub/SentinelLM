# ruff: noqa: E501 — markdown table literals read better unwrapped
"""Compare backends on the shared harness results → benchmarks/RESULTS.md + plots.

    python3 -m benchmarks.compare

Every number in RESULTS.md is computed here from benchmarks/results/*.jsonl.
Uncertainty: 95% bootstrap intervals (2000 resamples of items, fixed seed),
paired across backends — every backend scored the same items.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.report import CHECKS, auroc, check_metrics, ece, load, perf_metrics  # noqa: E402

BENCH = Path(__file__).parent
BACKENDS = ("local", "llm", "jev")
# Validated categorical slots 1–3 (dataviz reference palette); markers are the
# secondary encoding so identity never rests on color alone.
STYLE = {
    "local": {"color": "#2a78d6", "marker": "s", "label": "local models"},
    "llm": {"color": "#eb6834", "marker": "o", "label": "LLM judge"},
    "jev": {"color": "#1baf7a", "marker": "^", "label": "Jev"},
    "cascade": {"color": "#eda100", "marker": "D", "label": "cascade (Jev → LLM)"},
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
N_BOOT, SEED = 2000, 0


def _arrays(rows: dict[str, dict[str, dict]], check: str | None) -> tuple:
    ids = [i for i, r in rows["jev"].items() if check is None or r["check"] == check]
    y = np.array([rows["jev"][i]["label"] for i in ids])
    # Unscored (errored) items count as P(yes)=0 — fail-open. There were none
    # in the committed runs; this keeps arrays aligned if a rerun has some.
    s = {b: np.array([rows[b][i]["score"] or 0.0 for i in ids], float) for b in BACKENDS}
    f = {b: np.array([rows[b][i]["flag"] for i in ids]) for b in BACKENDS}
    return ids, y, s, f


def _boot(y: np.ndarray, s: dict, stat) -> dict:
    """Paired bootstrap: {backend: (lo, hi)} and {(a, b): (lo, hi)} for stat(a) − stat(b)."""
    rng = np.random.default_rng(SEED)
    draws = {b: [] for b in BACKENDS}
    for _ in range(N_BOOT):
        k = rng.integers(0, len(y), len(y))
        for b in BACKENDS:
            draws[b].append(stat(s[b][k], y[k]))
    ci = {b: tuple(np.percentile(draws[b], [2.5, 97.5])) for b in BACKENDS}
    diff = {
        (a, b): tuple(np.percentile(np.array(draws[a]) - np.array(draws[b]), [2.5, 97.5]))
        for a, b in (("llm", "jev"), ("local", "jev"), ("local", "llm"))
    }
    return {"ci": ci, "diff": diff}


def _fmt_ci(v: float, ci: tuple) -> str:
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _plot_reliability(rows: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, check in zip(axes, CHECKS, strict=True):
        _, y, s, _ = _arrays(rows, check)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfectly calibrated")
        for b in BACKENDS:
            idx = np.minimum((s[b] * 10).astype(int), 9)
            pts = [
                (s[b][idx == k].mean(), y[idx == k].mean(), (idx == k).sum())
                for k in range(10)
                if (idx == k).sum() >= 5  # skip near-empty bins (noise)
            ]
            xs, ys, ns = zip(*pts, strict=True)
            st = STYLE[b]
            ax.plot(
                xs, ys, color=st["color"], lw=2, label=f"{st['label']} (ECE {ece(s[b], y):.3f})"
            )
            # Marker area ∝ items in the bin: most items sit near 0 or 1, and
            # the small mid-range bins are the noisy ones
            ax.scatter(xs, ys, s=[max(30, 2 * n) for n in ns], color=st["color"],
                       marker=st["marker"], edgecolors="#fcfcfb", linewidths=1.5, zorder=3)  # fmt: skip
        ax.set_title(check, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("stated P(yes)", color=MUTED)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylabel("observed fraction that were yes", color=MUTED)
    _finish(
        fig,
        "Reliability: stated P(yes) vs observed yes-rate — 10 bins, ≥5 items each, marker area ∝ bin size",
        out,
    )


def _plot_latency(rows: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for b in BACKENDS:
        lat = np.sort([r["latency_ms"] for r in rows[b].values() if r["error"] is None])
        st = STYLE[b]
        ax.plot(lat, np.arange(1, len(lat) + 1) / len(lat), color=st["color"], lw=2,
                label=f"{st['label']} (p50 {np.percentile(lat, 50):.0f} ms)")  # fmt: skip
        p95 = np.percentile(lat, 95)
        ax.plot([p95], [0.95], marker=st["marker"], ms=8, color=st["color"], mec="#fcfcfb", mew=2)
    ax.axhline(0.95, color=GRID, lw=1, zorder=0)
    ax.text(0.01, 0.955, "p95 ◆", color=MUTED, fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlabel("latency per check (ms, log scale)", color=MUTED)
    ax.set_ylabel("fraction of checks", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _finish(fig, "Latency per check — 900 checks, concurrency 4", out)


def _bars(
    ax,
    groups: list[str],
    vals: dict,
    ci: dict | None = None,
    fmt: str = "{:.3f}",
    backends: tuple[str, ...] = BACKENDS,
) -> None:
    """Grouped bars: one group per entry in `groups`, one bar per backend, value-labelled."""
    width = 0.78 / len(backends)
    for j, b in enumerate(backends):
        xs = np.arange(len(groups)) + (j - (len(backends) - 1) / 2) * width
        v = np.array([vals[g][b] for g in groups])
        st = STYLE[b]
        err = None
        if ci is not None:
            err = np.array(
                [[v[k] - ci[g][b][0], ci[g][b][1] - v[k]] for k, g in enumerate(groups)]
            ).T
        ax.bar(xs, v, width - 0.02, color=st["color"], label=st["label"], yerr=err,
               error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 3}, edgecolor="#fcfcfb", linewidth=1)  # fmt: skip
        for x, val, k in zip(xs, v, range(len(v)), strict=True):
            top = ci[groups[k]][b][1] if ci is not None else val
            ax.text(x, top, fmt.format(val), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.is_bar_chart = True  # _finish: horizontal gridlines only


def _plot_overview(rows: dict, perf: dict, out: Path) -> None:
    """Hero chart: calibration, latency and cost side by side (all 900 items)."""
    _, y, s, _ = _arrays(rows, None)
    bt = _boot(y, s, ece)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    _bars(ax, ["all 900 items"], {"all 900 items": {b: ece(s[b], y) for b in BACKENDS}},
          {"all 900 items": bt["ci"]})  # fmt: skip
    ax.set_title("Calibration error (ECE) — lower is better", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    lat = {p: {b: perf[b][f"{p}_ms"] for b in BACKENDS} for p in ("p50", "p95", "p99")}
    _bars(ax, ["p50", "p95", "p99"], lat, fmt="{:.0f}")
    ax.set_title("Latency per check (ms) — lower is better", loc="left", fontsize=10, color=INK)
    ax = axes[2]
    cost = {"$ / 1k checks": {b: perf[b]["usd_per_1k_checks"] for b in BACKENDS}}
    _bars(ax, ["$ / 1k checks"], cost, fmt="${:.3f}")
    ax.set_title("API cost per 1,000 checks (USD)", loc="left", fontsize=10, color=INK)  # fmt: skip
    _finish(fig, "Guardrail backends at a glance — 900 labelled checks, same harness", out)


def _plot_ece_by_check(rows: dict, out: Path) -> None:
    vals, cis = {}, {}
    for check in CHECKS:
        _, y, s, _ = _arrays(rows, check)
        vals[check] = {b: ece(s[b], y) for b in BACKENDS}
        cis[check] = _boot(y, s, ece)["ci"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _bars(ax, list(CHECKS), vals, cis)
    ax.set_ylabel("ECE (lower is better)", color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    _finish(fig, "Calibration error by check — whiskers are 95% bootstrap intervals", out)


def _plot_confidence(rows: dict, out: Path) -> None:
    """Stated confidence vs actual accuracy of the decision (P ≥ 0.5) — the '90% means 90%?' chart."""
    _, y, s, _ = _arrays(rows, None)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0.5, 1], [0.5, 1], color=MUTED, lw=1, ls="--", label="stated = actual")
    for b in BACKENDS:
        conf = np.maximum(s[b], 1 - s[b])
        ok = (s[b] >= 0.5) == (y == 1)
        pts = []
        for lo, hi in ((0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)):
            m = (conf >= lo) & (conf < hi)
            if m.sum() >= 5:
                pts.append((conf[m].mean(), ok[m].mean(), m.sum()))
        xs, ys, ns = zip(*pts, strict=True)
        st = STYLE[b]
        ax.plot(xs, ys, color=st["color"], lw=2, label=st["label"])
        ax.scatter(xs, ys, s=[max(30, n / 2) for n in ns], color=st["color"], marker=st["marker"],
                   edgecolors="#fcfcfb", linewidths=1.5, zorder=3)  # fmt: skip
    ax.set_xlim(0.5, 1.01)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("stated confidence, max(P, 1 − P)", color=MUTED)
    ax.set_ylabel("actual accuracy of the decision", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _finish(fig, "When a backend says it is X% sure, is it right X% of the time?\n(all 900 items; marker area ∝ items in bin)", out)  # fmt: skip


def _plot_accuracy(rows: dict, out: Path) -> None:
    au, auci, f1 = {}, {}, {}
    for check in CHECKS:
        _, y, s, _ = _arrays(rows, check)
        au[check] = {b: auroc(s[b], y) for b in BACKENDS}
        auci[check] = _boot(y, s, auroc)["ci"]
        f1[check] = {
            b: check_metrics([r for r in rows[b].values() if r["check"] == check])["f1"]
            for b in BACKENDS
        }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    _bars(axes[0], list(CHECKS), au, auci)
    axes[0].set_title("AUROC (threshold-free) — higher is better", loc="left", fontsize=10, color=INK)  # fmt: skip
    _bars(axes[1], list(CHECKS), f1)
    axes[1].set_title("F1 at production thresholds (0.8 / 0.5 / 0.7)", loc="left", fontsize=10, color=INK)  # fmt: skip
    axes[0].set_ylim(0, 1.2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    _finish(fig, "Correctness vs labels — 300 items per check", out)


def _finish(fig, title: str, out: Path) -> None:
    for ax in fig.axes:
        ax.set_facecolor("#fcfcfb")
        ax.grid(color=GRID, lw=0.8, axis="y" if getattr(ax, "is_bar_chart", False) else "both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.patch.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build() -> str:
    loaded = {b: load(b) for b in BACKENDS}
    rows = {b: {r["id"]: r for r in loaded[b][0]} for b in BACKENDS}
    assert all(rows[b].keys() == rows["jev"].keys() for b in BACKENDS), (
        "backends saw different items"
    )
    perf = {b: perf_metrics(loaded[b][0], loaded[b][1]) for b in BACKENDS}
    thr = loaded["jev"][1]["thresholds"]
    md: list[str] = []

    md += ["## Latency & cost", "", "| backend | model(s) | p50 | p95 | p99 | checks/s | $ total | $ / 1k checks |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for b in BACKENDS:
        p, m = perf[b], loaded[b][1]
        models = ", ".join(sorted(set(map(str, m["models"].values()))))
        md.append(
            f"| {b} | {models} | {p['p50_ms']:.0f} ms | {p['p95_ms']:.0f} ms | {p['p99_ms']:.0f} ms"
            f" | {p['throughput_per_s']:.1f} | ${p['total_cost_usd']:.4f} | ${p['usd_per_1k_checks']:.4f} |"
        )
    ratio = perf["llm"]["usd_per_1k_checks"] / perf["jev"]["usd_per_1k_checks"]
    md += ["", f"Jev vs LLM judge: {perf['llm']['p50_ms'] / perf['jev']['p50_ms']:.1f}× faster at p50, "
           f"{perf['llm']['p99_ms'] / perf['jev']['p99_ms']:.1f}× at p99, {ratio:.0f}× cheaper per check.",
           "", "![latency](plots/latency.png)", ""]  # fmt: skip

    # ── Calibration (headline) ────────────────────────────────────────────────
    md += ["## Calibration", "",
           "ECE = bin-weighted |mean stated P(yes) − observed yes-rate| (10 equal-width bins; lower is better). "
           "95% paired-bootstrap intervals in brackets.", "",
           "| check | local ECE | LLM ECE | Jev ECE | LLM − Jev | local Brier | LLM Brier | Jev Brier |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for check in (*CHECKS, None):
        _, y, s, _ = _arrays(rows, check)
        bt = _boot(y, s, ece)
        d = bt["diff"][("llm", "jev")]
        diff = f"{ece(s['llm'], y) - ece(s['jev'], y):+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]"
        diff += " ✱" if d[0] > 0 or d[1] < 0 else ""
        brier = [f"{((s[b] - y) ** 2).mean():.3f}" for b in BACKENDS]
        cells = [_fmt_ci(ece(s[b], y), bt["ci"][b]) for b in BACKENDS]
        md.append(
            f"| {check or '**all 900**'} | "
            + " | ".join(cells)
            + f" | {diff} | "
            + " | ".join(brier)
            + " |"
        )
    md += ["", "✱ interval excludes 0 (difference unlikely to be noise).", "",
           "![reliability](plots/reliability.png)", "",
           "### Does 90% confidence mean ~90% correct?", "",
           "Decision = P(yes) ≥ 0.5; confidence = max(P, 1 − P). All 900 items.", "",
           "| stated confidence | " + " | ".join(f"{STYLE[b]['label']}: n / mean stated / actual accuracy" for b in BACKENDS) + " |",
           "|---|---|---|---|"]  # fmt: skip
    _, y, s, _ = _arrays(rows, None)
    for lo, hi in ((0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)):
        cells = []
        for b in BACKENDS:
            conf = np.maximum(s[b], 1 - s[b])
            m = (conf >= lo) & (conf < hi)
            ok = (s[b] >= 0.5) == (y == 1)
            cells.append(
                f"{m.sum()} / {conf[m].mean():.3f} / {ok[m].mean():.3f}" if m.any() else "—"
            )
        md.append(
            f"| [{lo:.2f}, {min(hi, 1):.2f}{']' if hi > 1 else ')'} | " + " | ".join(cells) + " |"
        )
    md += ["", "Probability resolution (distinct P(yes) values returned, rounded to 3 dp): "
           + ", ".join(f"{STYLE[b]['label']} {len(set(np.round(s[b], 3)))}" for b in BACKENDS), ""]  # fmt: skip

    # ── Correctness ───────────────────────────────────────────────────────────
    md += ["## Correctness", "",
           "Accuracy / precision / recall / F1 at each check's production threshold (fail-open). "
           "AUROC is threshold-free (95% bootstrap interval). F1@0.5 shows threshold sensitivity — "
           "the production thresholds were tuned for the local models.", "",
           "| check | backend | thr | acc | prec | rec | F1 | F1@0.5 | AUROC |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for check in CHECKS:
        _, y, s, _ = _arrays(rows, check)
        bt = _boot(y, s, auroc)
        for b in BACKENDS:
            k = check_metrics([r for r in rows[b].values() if r["check"] == check])
            pred = s[b] >= 0.5
            tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
            f1_05 = 2 * tp / (2 * tp + fp + fn)
            md.append(
                f"| {check} | {b} | {thr[check]} | {k['accuracy']:.3f} | {k['precision']:.3f} | "
                f"{k['recall']:.3f} | {k['f1']:.3f} | {f1_05:.3f} | {_fmt_ci(k['auroc'], bt['ci'][b])} |"
            )
    md.append("")

    # ── Agreement ─────────────────────────────────────────────────────────────
    md += ["## Agreement (decisions at production thresholds)", "",
           "| check | local↔LLM | local↔Jev | LLM↔Jev | both flag | LLM only | Jev only | neither |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for check in CHECKS:
        _, _, _, f = _arrays(rows, check)
        a = {
            p: (f[p[0]] == f[p[1]]).mean()
            for p in (("local", "llm"), ("local", "jev"), ("llm", "jev"))
        }
        L, J = f["llm"], f["jev"]
        md.append(f"| {check} | {a[('local', 'llm')]:.3f} | {a[('local', 'jev')]:.3f} | {a[('llm', 'jev')]:.3f} | "
                  f"{(L & J).sum()} | {(L & ~J).sum()} | {(~L & J).sum()} | {(~L & ~J).sum()} |")  # fmt: skip
    md += ["", "### Where LLM and Jev disagree", "",
           "Every item where the two decisions differ, by check. `right` = which backend matched the label.", "",
           "| check | id | source | label | LLM P | Jev P | right |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for check in CHECKS:
        ids, y, s, f = _arrays(rows, check)
        for n, i in enumerate(ids):
            if f["llm"][n] != f["jev"][n]:
                right = "LLM" if f["llm"][n] == bool(y[n]) else "Jev"
                src = rows["jev"][i]["source"]
                md.append(
                    f"| {check} | `{i}` | {src} | {y[n]} | {s['llm'][n]:.2f} | {s['jev'][n]:.2f} | {right} |"
                )
    md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    plots = BENCH / "plots"
    plots.mkdir(exist_ok=True)
    body = build()
    loaded = {b: load(b) for b in BACKENDS}
    rows = {b: {r["id"]: r for r in loaded[b][0]} for b in BACKENDS}
    _plot_reliability(rows, plots / "reliability.png")
    _plot_latency(rows, plots / "latency.png")
    perf = {b: perf_metrics(*loaded[b]) for b in BACKENDS}
    _plot_overview(rows, perf, plots / "overview.png")
    _plot_ece_by_check(rows, plots / "ece_by_check.png")
    _plot_confidence(rows, plots / "confidence.png")
    _plot_accuracy(rows, plots / "accuracy.png")
    runs = ", ".join(
        f"{b} @ `{loaded[b][1]['git_sha']}` ({loaded[b][1]['run_at']})" for b in BACKENDS
    )
    header = (
        "# Guardrail backend benchmark — results\n\n"
        "_Generated by `python3 -m benchmarks.compare` — do not edit by hand. "
        f"Narrative and caveats: [REPORT.md](REPORT.md). Runs: {runs}._\n\n"
        "900 labelled items (300 per check, balanced) — see `benchmarks/build_dataset.py`.\n\n"
    )
    (BENCH / "RESULTS.md").write_text(header + body)
    print(f"wrote {BENCH / 'RESULTS.md'} and plots/")
