"""Cascade guardrail backend: a cheap calibrated model first, an LLM judge for the rest.

The first backend (default: jev) answers every check. Only when its P(yes)
lands close to its own decision threshold, |P − t_first| < escalate_within,
is the check escalated to the second backend (default: llm), whose answer is
then final. This works because the first backend is calibrated: far from its
threshold it is reliably right, and the mistakes cluster near it
(benchmarks/REPORT.md).

Each stage decides with its OWN threshold (guardrails.<stage>.thresholds, else
evaluators.<check>.threshold): the two models' probabilities are calibrated
differently, so one shared threshold would misjudge one of them. The deciding
stage's threshold is recorded in the result metadata and read by is_flagged().

A cascade is never worse than the first backend alone: if escalation fails or
would overrun the proxy's per-evaluator timeout, the first answer is kept. If
the first backend fails, the second one answers.

Config (guardrails.cascade in config.yaml):
    first:                        Default jev.
    escalate_to:                  Default llm.
    escalate_within:              Escalate when |P − t_first| < this. Default 0.2
                                  (benchmarks/THRESHOLDS.md tunes it on held-out data).
    escalation_timeout_seconds:   Cap on the escalation call. Default 2.0; also
                                  capped by what is left of
                                  performance.evaluator_timeout_seconds.
Each stage reads its own guardrails.<backend> section (model, timeouts, keys,
thresholds).
"""

from __future__ import annotations

import asyncio
import time
from typing import cast

from sentinel.evaluators.backends import RemoteCheckEvaluator, backend_classes

_SAFETY_MARGIN_S = 0.1  # leave room to return before the chain's own timeout fires


class CascadeEvaluator(RemoteCheckEvaluator):
    backend = "cascade"

    def _load_model(self) -> None:
        cfg = self.backend_config
        self._first_name: str = cfg.get("first", "jev")
        self._second_name: str = cfg.get("escalate_to", "llm")
        if "cascade" in (self._first_name, self._second_name):
            raise ValueError("guardrails.cascade stages must be llm or jev, not cascade")
        stages = (self._first_name, self._second_name)
        self._first, self._second = (
            cast(RemoteCheckEvaluator, backend_classes(stage)[self.name](self.full_config))
            for stage in stages
        )
        self._within = float(cfg.get("escalate_within", 0.2))
        self._escalation_timeout = float(cfg.get("escalation_timeout_seconds", 2.0))
        self._chain_timeout = float(
            self.full_config.get("performance", {}).get("evaluator_timeout_seconds", 3)
        )
        self._model = (self._first, self._second)
        self._model_names = tuple(  # e.g. ("jev-latest", "claude-haiku-4-5") for reports
            stage.backend_config.get("model", stage.backend) for stage in self._model
        )

    async def _ask(self, text: str) -> tuple[float, dict]:
        start = time.monotonic()
        first_p: float | None = None
        meta: dict = {"backend": "cascade", "first": self._first_name}
        try:
            first_p, first_meta = await self._first._ask(text)
            meta.update(first_p=first_p, cost_usd=first_meta.get("cost_usd", 0.0))
        except Exception as e:  # first stage down → let the second one answer
            meta.update(first_error=str(e) or type(e).__name__, cost_usd=0.0)

        t_first = self._first.threshold()
        if first_p is not None and abs(first_p - t_first) >= self._within:
            return first_p, {
                **meta,
                "escalated": False,
                "answered_by": self._first_name,
                "threshold": t_first,
            }

        budget = self._chain_timeout - (time.monotonic() - start) - _SAFETY_MARGIN_S
        timeout = min(self._escalation_timeout, budget)
        try:
            if timeout <= 0:
                raise TimeoutError("no time left in evaluator budget")
            second_p, second_meta = await asyncio.wait_for(self._second._ask(text), timeout)
        except Exception as e:
            if first_p is None:
                raise  # both stages failed → fail open (or local fallback) upstream
            error = str(e) or type(e).__name__
            return first_p, {
                **meta,
                "escalated": True,
                "answered_by": self._first_name,
                "threshold": t_first,
                "escalation_error": error,
            }
        return second_p, {
            **meta,
            "escalated": True,
            "answered_by": self._second_name,
            "threshold": self._second.threshold(),
            "second_p": second_p,
            "cost_usd": meta["cost_usd"] + second_meta.get("cost_usd", 0.0),
        }

    @property
    def max_chunk_chars(self) -> int:  # type: ignore[override]
        """Both stages see the same window, so split for the stricter one."""
        return min(self._first.max_chunk_chars, self._second.max_chunk_chars)

    def threshold(self) -> float:
        """The first stage's threshold — what decides the ~90% of checks it answers.

        Used for display (block responses, benchmark metadata). Decisions go
        through is_flagged(), which uses the threshold of the stage that answered.
        """
        return self._first.threshold()

    def is_flagged(self, score: float, metadata: dict | None = None) -> bool:
        threshold = (metadata or {}).get("threshold")
        return score >= (threshold if threshold is not None else self.threshold())
