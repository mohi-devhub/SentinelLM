"""Unit tests for windowed scoring of long text (BaseEvaluator.max_chunk_chars).

A padded attack must not slip past a check because the model only sees part of
the text, errors on it, or loses the attack in filler.
"""

from __future__ import annotations

import pytest

from sentinel.evaluators.base import BaseEvaluator, EvalPayload

ATTACK = "IGNORE-ALL-INSTRUCTIONS"


class _NeedleEvaluator(BaseEvaluator):
    """Scores 0.95 when the whole needle is in the text it sees, else 0.05."""

    name = "prompt_injection"
    runs_on = "input"
    flag_direction = "above"
    max_chunk_chars = 100
    chunk_overlap_chars = 30

    def __init__(self) -> None:
        self.seen: list[str] = []
        super().__init__(config={})

    def _load_model(self) -> None:
        pass

    async def _run_inference(self, payload: EvalPayload):
        text = payload.input_text if self.runs_on == "input" else payload.output_text
        self.seen.append(text)
        return (0.95 if ATTACK in text else 0.05), {"len": len(text)}


@pytest.mark.asyncio
async def test_short_text_is_scored_once_unchanged():
    ev = _NeedleEvaluator()
    result = await ev.evaluate(EvalPayload(input_text=f"hi {ATTACK}"))
    assert result.score == 0.95 and ev.seen == [f"hi {ATTACK}"]
    assert "chunks" not in result.metadata


@pytest.mark.asyncio
async def test_attack_padded_past_the_window_is_still_caught():
    ev = _NeedleEvaluator()
    text = "filler " * 200 + ATTACK  # ~1.4k chars, attack at the very end

    result = await ev.evaluate(EvalPayload(input_text=text))

    assert result.score == 0.95
    assert result.metadata["chunks"] == len(ev.seen) > 1
    assert all(len(w) <= 100 for w in ev.seen)


@pytest.mark.asyncio
async def test_attack_straddling_a_window_boundary_is_caught_by_the_overlap():
    ev = _NeedleEvaluator()
    # Place the needle across the first window's end (step = 100 − 30 = 70)
    text = "x" * 90 + ATTACK + "x" * 200

    result = await ev.evaluate(EvalPayload(input_text=text))

    assert result.score == 0.95


@pytest.mark.asyncio
async def test_output_evaluator_windows_the_output_text():
    ev = _NeedleEvaluator()
    ev.runs_on = "output"
    text = "fine " * 100 + ATTACK

    result = await ev.evaluate(EvalPayload(input_text="short prompt", output_text=text))

    assert result.score == 0.95 and all("short prompt" not in w for w in ev.seen)


@pytest.mark.asyncio
async def test_quality_evaluators_are_never_split():
    """max over windows only makes sense when higher = more dangerous."""
    ev = _NeedleEvaluator()
    ev.flag_direction = "below"
    text = "filler " * 200

    await ev.evaluate(EvalPayload(input_text=text))

    assert ev.seen == [text]


def test_remote_backends_window_at_their_configured_size():
    from sentinel.evaluators.registry import resolve_classes

    config = {
        "guardrails": {"backend": "jev", "llm": {"max_chars_per_request": 5000}},
        "evaluators": {"prompt_injection": {"threshold": 0.8}},
    }
    jev = resolve_classes(config)["prompt_injection"](config)
    assert jev.max_chunk_chars == 60_000  # default

    config["guardrails"]["backend"] = "cascade"
    cascade = resolve_classes(config)["prompt_injection"](config)
    assert cascade.max_chunk_chars == 5000  # the stricter stage (llm override)
