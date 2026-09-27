"""TypeSafe Jev guardrail backend (System One).

Each check is a typed Noul question ("is this true?") whose answer is a
calibrated P(yes) — used directly as the score. No text generation, so no
parsing and no malformed output.

Batching: Jev answers many questions about one `state` in a single request,
evaluated in parallel and in isolation. The input chain starts its evaluators
as concurrent tasks, so every Jev question for the same text that arrives in
the same event-loop tick is coalesced into one request (e.g. prompt_injection
+ pii → one call). Cost is split evenly across the batched questions.

Config (guardrails.jev in config.yaml):
    model:               Jev model. Default jev-latest.
    timeout_seconds:     Per-request timeout. Default 2.
    max_retries:         SDK retries on 429/5xx/timeouts. Default 1.
    input_usd_per_mtok:  Cost accounting (output tokens are free). Default 0.042.
    fallback:            open | local — see RemoteCheckEvaluator.
API key: JEV_KEY (via settings).
"""

from __future__ import annotations

import asyncio
from typing import Any

from sentinel.evaluators.backends import RemoteCheckEvaluator


class _Batcher:
    """Coalesces questions about the same state into one system_one() call."""

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model
        # state → {question key → (question, futures waiting on its answer)}
        self._pending: dict[str, dict[str, tuple[Any, list[asyncio.Future]]]] = {}

    async def ask(self, state: str, key: str, question: Any) -> tuple[float, dict]:
        loop = asyncio.get_running_loop()
        batch = self._pending.get(state)
        if batch is None:
            batch = self._pending[state] = {}
            # First step runs after the callbacks already queued this tick —
            # i.e. after sibling evaluator tasks have added their questions.
            loop.create_task(self._flush(state))
        fut = loop.create_future()
        batch.setdefault(key, (question, []))[1].append(fut)
        # shield: a caller cancelled by the chain's short-circuit must not
        # cancel the shared request its siblings are still waiting on
        return await asyncio.shield(fut)

    async def _flush(self, state: str) -> None:
        batch = self._pending.pop(state)
        futures = [f for _, fs in batch.values() for f in fs]
        try:
            response = await self._client.system_one(
                state=state,
                questions={key: q for key, (q, _) in batch.items()},
                model=self._model,
            )
            input_tokens = response.usage.input_tokens
            for key, (_, fs) in batch.items():
                meta = {
                    "backend": "jev",
                    "model": response.model,
                    "input_tokens": input_tokens,  # whole batched request
                    "batch_size": len(batch),
                }
                for f in fs:
                    if not f.done():
                        f.set_result((float(response.nouls[key].noul), meta))
        except Exception as e:
            for f in futures:
                if not f.done():
                    f.set_exception(e)
                    f.exception()  # mark retrieved: a cancelled caller never awaits it


_batcher: _Batcher | None = None  # one client + batcher per process, shared by all checks


class JevEvaluator(RemoteCheckEvaluator):
    backend = "jev"

    def _load_model(self) -> None:
        global _batcher
        if _batcher is None:
            from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy  # noqa: PLC0415

            from sentinel.settings import get_settings  # noqa: PLC0415

            client = AsyncTypeSafeClient(
                api_key=get_settings().jev_api_key or None,
                timeout=float(self.backend_config.get("timeout_seconds", 2)),
                retry=RetryPolicy(max_retries=int(self.backend_config.get("max_retries", 1))),
            )
            _batcher = _Batcher(client, self.backend_config.get("model", "jev-latest"))
        self._model = _batcher

    async def _ask(self, text: str) -> tuple[float, dict]:
        from typesafe_sdk import Noul, NoulCriteria  # noqa: PLC0415

        c = self.check
        question = Noul(instructions=c.question, criteria=NoulCriteria(true=c.yes, false=c.no))
        probability, meta = await self._model.ask(text, self.name, question)
        price = float(self.backend_config.get("input_usd_per_mtok", 0.042))
        cost = meta["input_tokens"] * price / 1e6 / meta["batch_size"]
        return probability, {**meta, "cost_usd": cost}
