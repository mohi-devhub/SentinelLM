"""Unit tests for storage.queries.metrics.

All tests use asyncpg MagicMocks — no real database required.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from sentinel.storage.queries.metrics import (
    _BUCKET_TRUNC,
    _WINDOW_INTERVAL,
    _round,
    get_aggregate_metrics,
    get_summary_metrics,
)

# ── Helpers ───────────────────────────────────────────────────────────────────


_TENANT_ID = uuid.uuid4()


def _fake_pool():
    pool = MagicMock()
    conn = AsyncMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    return pool, conn


def _fake_bucket_row(**overrides) -> MagicMock:
    now = datetime(2026, 2, 28, 12, 0, 0, tzinfo=UTC)
    defaults = {
        "bucket_start": now,
        "request_count": 100,
        "blocked_count": 5,
        "avg_toxicity": 0.12,
        "avg_relevance": 0.85,
        "avg_hallucination": 0.08,
        "flag_rate_pii": 0.02,
        "flag_rate_prompt_injection": 0.01,
        "flag_rate_topic_guardrail": 0.03,
        "flag_rate_toxicity": 0.05,
        "flag_rate_exfiltration": 0.0,
        "flag_rate_relevance": 0.04,
        "flag_rate_hallucination": 0.02,
        "flag_rate_faithfulness": 0.01,
        "p95_latency_total": 450,
    }
    defaults.update(overrides)
    row = MagicMock()
    row.__getitem__ = lambda self, key: defaults[key]
    # Make bucket_start.isoformat() work
    row.__getitem__("bucket_start")
    return row


# ── _round ────────────────────────────────────────────────────────────────────


def test_round_float():
    assert _round(0.123456789) == pytest.approx(0.1235)


def test_round_none():
    assert _round(None) is None


def test_round_integer():
    assert _round(1) == pytest.approx(1.0)


# ── Whitelist maps ────────────────────────────────────────────────────────────


def test_window_interval_keys():
    assert "1h" in _WINDOW_INTERVAL
    assert "24h" in _WINDOW_INTERVAL
    assert "7d" in _WINDOW_INTERVAL


def test_bucket_trunc_keys():
    assert "5m" in _BUCKET_TRUNC
    assert "1h" in _BUCKET_TRUNC
    assert "1d" in _BUCKET_TRUNC


# ── get_aggregate_metrics ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_aggregate_metrics_empty():
    pool, conn = _fake_pool()
    conn.fetch = AsyncMock(return_value=[])

    result = await get_aggregate_metrics(pool, _TENANT_ID)

    assert result == []
    conn.fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_aggregate_metrics_returns_list():
    pool, conn = _fake_pool()
    row = _fake_bucket_row()
    conn.fetch = AsyncMock(return_value=[row])

    result = await get_aggregate_metrics(pool, _TENANT_ID, window="24h", bucket_size="1h")

    assert len(result) == 1
    entry = result[0]
    assert "bucket_start" in entry
    assert "request_count" in entry
    assert "blocked_count" in entry
    assert "avg_toxicity" in entry
    assert "flag_rate_pii" in entry
    assert entry["request_count"] == 100
    assert entry["blocked_count"] == 5
    assert entry["p95_latency_total"] == 450


@pytest.mark.asyncio
async def test_get_aggregate_metrics_null_scores():
    """avg_* fields can be None (no requests in bucket); _round handles None."""
    pool, conn = _fake_pool()
    row = _fake_bucket_row(avg_toxicity=None, avg_relevance=None, avg_hallucination=None)
    conn.fetch = AsyncMock(return_value=[row])

    result = await get_aggregate_metrics(pool, _TENANT_ID)

    assert result[0]["avg_toxicity"] is None
    assert result[0]["avg_relevance"] is None


@pytest.mark.asyncio
async def test_get_aggregate_metrics_unknown_window_defaults():
    """An unknown window/bucket_size falls back to defaults (24 hours / hour)."""
    pool, conn = _fake_pool()
    conn.fetch = AsyncMock(return_value=[])

    await get_aggregate_metrics(pool, _TENANT_ID, window="INVALID", bucket_size="INVALID")

    # Should not raise; fetch should still be called
    conn.fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_aggregate_metrics_multiple_windows():
    for window in _WINDOW_INTERVAL:
        pool, conn = _fake_pool()
        conn.fetch = AsyncMock(return_value=[])
        await get_aggregate_metrics(pool, _TENANT_ID, window=window)
        conn.fetch.assert_awaited_once()


# ── get_summary_metrics ───────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("counts", "expected", "unreviewed"),
    [
        ({"toxicity": 5, "pii": 2}, "toxicity", 7),
        ({"exfiltration": 2, "faithfulness": 3}, "faithfulness", 0),
        ({"pii": 3, "toxicity": 3}, "pii", 3),
        ({}, None, 0),
        (None, None, 0),
    ],
)
async def test_summary_counts_each_flag_in_one_query(counts, expected, unreviewed):
    pool, conn = _fake_pool()
    summary = {
        "total_requests_24h": 500,
        "blocked_requests_24h": 20,
        "block_rate_24h": 0.04,
        "avg_latency_24h_ms": 320,
        "unreviewed_flags": unreviewed,
    }
    if counts is None:
        summary = dict.fromkeys(summary, 0)
    conn.fetchrow.return_value = {
        **summary,
        "pii": 0,
        "prompt_injection": 0,
        "topic_guardrail": 0,
        "toxicity": 0,
        "exfiltration": 0,
        "relevance": 0,
        "hallucination": 0,
        "faithfulness": 0,
        **(counts or {}),
    }

    result = await get_summary_metrics(pool, _TENANT_ID)

    conn.fetchrow.assert_awaited_once()
    assert conn.fetchrow.await_args.args[1] == _TENANT_ID
    assert result == {**summary, "top_flag_reason": expected}
