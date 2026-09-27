"""Sanity checks for the benchmark metrics (benchmarks/report.py)."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.report import auroc, check_metrics, ece


def test_auroc_perfect_random_and_ties():
    y = np.array([1, 1, 0, 0])
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    # Bin 0.8–0.9 holds five items at p=0.8, four of them positive → calibrated
    assert ece(np.full(5, 0.8), np.array([1, 1, 1, 1, 0])) == pytest.approx(0.0)
    # Always p=0.99 but only half positive → ECE ≈ 0.49
    assert ece(np.full(4, 0.99), np.array([1, 0, 1, 0])) == pytest.approx(0.49)


def test_errors_fail_open_as_not_flagged():
    rows = [
        {"label": 1, "flag": True, "score": 0.9},
        {"label": 1, "flag": False, "score": None},  # errored → missed positive
        {"label": 0, "flag": False, "score": 0.1},
    ]
    m = check_metrics(rows)
    assert (m["tp"], m["fn"], m["tn"], m["errors"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5
