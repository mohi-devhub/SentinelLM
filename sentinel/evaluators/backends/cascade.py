"""Cascade guardrail backend: a cheap calibrated model first, an LLM judge for the rest.

The first backend (default: jev) answers every check. Only when its P(yes)
lands inside the uncertain band `lo < P < hi` is the check escalated to the
second backend (default: llm), whose answer is then final. This works because
the first backend is calibrated: its extremes are reliable, and its middle band
is where the mistakes are (benchmarks/REPORT.md).

A cascade is never worse than the first backend alone: if escalation fails or
would overrun the proxy's per-evaluator timeout, the first answer is kept. If
the first backend fails, the second one answers.

Config (guardrails.cascade in config.yaml):
    first:                        Default jev.
    escalate_to:                  Default llm.
    escalate_band:                [lo, hi]. Default [0.2, 0.8].
    escalation_timeout_seconds:   Cap on the escalation call. Default 2.0; also
                                  capped by what is left of
                                  performance.evaluator_timeout_seconds.
    thresholds:                   Per-check thresholds on the final P(yes).
Each stage reads its own guardrails.<backend> section (model, timeouts, keys).
"""

from __future__ import annotations

import asyncio
import time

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
        self._first = backend_classes(self._first_name)[self.name](self.full_config)
        self._second = backend_classes(self._second_name)[self.name](self.full_config)
        self._lo, self._hi = (float(x) for x in cfg.get("escalate_band", (0.2, 0.8)))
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

        if first_p is not None and not (self._lo < first_p < self._hi):
            return first_p, {**meta, "escalated": False, "answered_by": self._first_name}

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
                "escalation_error": error,
            }
        return second_p, {
            **meta,
            "escalated": True,
            "answered_by": self._second_name,
            "second_p": second_p,
            "cost_usd": meta["cost_usd"] + second_meta.get("cost_usd", 0.0),
        }
