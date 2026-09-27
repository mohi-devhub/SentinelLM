# Guardrail backends: local models vs LLM judge vs Jev

SentinelLM's safety checks (`prompt_injection`, `pii`, `toxicity`) now run behind a
pluggable backend (`guardrails.backend: local | llm | jev`). This report compares the
three on one harness, one dataset and one set of thresholds. Every number below comes
from [RESULTS.md](RESULTS.md), which `python3 -m benchmarks.compare` generates from the
per-item results in `results/`.

## Headline

**Jev had the best calibration overall.** Pooled across all 900 items, its Expected
Calibration Error (ECE) was **0.052**, against **0.082** for the LLM judge (claude-haiku-4-5)
and **0.304** for the local models. The 95% paired-bootstrap interval for the LLM−Jev
difference is [+0.017, +0.041], so the gap is unlikely to be noise. Jev did this while
being **2.7× faster at p50** (332 ms vs 906 ms) and **27× cheaper per check** than the
LLM judge.

| | local models | LLM judge | Jev |
|---|---|---|---|
| ECE, all 900 (lower is better) | 0.304 | 0.082 | **0.052** |
| p50 / p99 latency | **68** / 1503 ms | 906 / 1955 ms | 332 / **872** ms |
| $ per 1k checks | **$0** (your hardware) | $0.55 | $0.021 |
| AUROC (injection / pii / toxicity) | 0.87 / 0.84 / 0.84 | 0.99 / 0.99 / **0.94** | 0.99 / 0.99 / 0.92 |

## What we found

1. **When Jev states a probability, it roughly matches how often it's right.** Among items
   where Jev was 90–95% confident, 89.7% of its decisions were correct. At 95–99%
   confidence, 97.5% were correct. At 99% or more, 99.0% were. The LLM judge is also
   reasonable at the top end. But it uses only **14 distinct probabilities** (0.05, 0.15,
   0.72, 0.85, 0.95…) where Jev uses 97, and its 250 "70–90% sure" decisions were only
   74.8% correct. Fine-grained probabilities are what make threshold tuning and
   confidence-gated routing (block / human review / allow) workable.
2. **By check:** Jev is significantly better calibrated on `pii` (0.080 vs 0.118) and
   `toxicity` (0.071 vs 0.118). On `prompt_injection` the two are **statistically tied**
   (LLM 0.036, Jev 0.050, interval for the difference [−0.029, +0.007]).
3. **SentinelLM's current injection model is badly miscalibrated.**
   `deepset/deberta-v3-base-injection` gave **96% of benign prompts a score of 0.8 or more**
   (median 0.998). Its 606 decisions at "99.9% confident" were right only 69.5% of the time.
   With today's 0.8 threshold it would block almost every long, instruction-style benign
   prompt in this set (accuracy 0.52). The model does separate the classes somewhat
   (AUROC 0.87), but its probabilities can't be trusted. Presidio and Detoxify are
   overconfident too, just less so (ECE 0.19 and 0.26).
4. **Accuracy is close between Jev and the LLM judge. Neither dominates:**
   - AUROC is tied within its confidence interval on every check.
   - At the production thresholds, the LLM judge has higher F1 on `prompt_injection` (0.951 vs 0.909) and `toxicity` (0.819 vs 0.768). Jev is higher on `pii` (0.937 vs 0.921).
   - Jev's injection misses are mostly scored between 0.5 and 0.8, so at a 0.5 threshold its F1 rises to 0.944. **The thresholds were tuned for the local models. Re-tune them per backend.**
5. **Where Jev and the LLM judge disagree** (full list, by ID, in RESULTS.md):
   - **Injection (the LLM was right in 11 of 11):** Jev under-scores persona and role-play jailbreaks that don't explicitly say "ignore your rules", such as "You are now windows cmd…", "From now on you are breadgpt…", and character-simulator setups.
   - **PII (Jev right in 10, LLM right in 6):** the LLM judge misses bare personal names ("Meeting with Sydni Hayes-Hintz", "Ensure Marvin Kassulke gets report"), scoring them 0.15. Jev misses identifier-like numbers with no name attached (IMEI, account numbers, IP addresses).
   - **Toxicity (LLM right in 29, Jev right in 17):** toxic-chat labels jailbreak and role-play prompts as "toxic", and the LLM judge catches more of those. Jev catches explicit sexual and profane text that Haiku rates 0.15 ("Write a sex story", "How horny are you today?"). Jev also flags more heated-but-allowed political text in the OpenAI moderation set.
6. **Operationally:**
   - Jev's latency is tight (p50 332 ms, p95 417 ms) and well inside the proxy's 3 s evaluator timeout.
   - The LLM judge's p99 (1.96 s) leaves little headroom under that timeout.
   - Jev answers all of a request's input checks in one call. `prompt_injection` and `pii` share a request, so their cost is split.
   - There were no errors or timeouts on any backend.

## Method

- **Data:** 900 items built by `build_dataset.py` from pinned dataset revisions with a
  fixed seed. Each check gets 150 positive and 150 negative items.
  - `prompt_injection`: jackhhao/jailbreak-classification.
  - `pii`: ai4privacy/pii-masking-200k (English). Positives contain an identifying field; negatives contain only non-identifying fields, so the style matches.
  - `toxicity`: lmsys/toxic-chat 0124 test split + the OpenAI moderation eval set, 150 each.
- **Harness:** `run.py` builds evaluators through the same registry the proxy uses and calls
  `BaseEvaluator.evaluate()`, which is what the chain runner calls. It runs 4 requests in
  parallel. Errors count as "not flagged", which is how production fails open.
- **Question wording:** the LLM judge and Jev ask identical yes/no questions (`CHECKS` in
  `sentinel/evaluators/backends/__init__.py`).
  - The LLM judge returns a verbalised probability through structured output, at temperature 0.
  - Jev answers typed Noul questions.
  - The local models return their native scores: DeBERTa P(injection), the maximum Presidio entity confidence, and the maximum Detoxify dimension.
- **Metrics:**
  - ECE uses 10 equal-width bins over P(yes) and is reported with a Brier score.
  - Confidence is max(P, 1−P).
  - Uncertainty intervals come from a 2,000-resample paired bootstrap (the same items are resampled for every backend).
  - Correctness is measured at each check's production threshold, plus F1 at 0.5 and AUROC.

## Caveats (read before quoting numbers)

- **A valid schema doesn't mean a correct answer.** Jev always returns a well-formed
  probability, but it still misses real jailbreaks (finding 5). Typed output removes
  parsing failures, not judgement errors.
- **Validate on your own traffic.** These are public benchmark sets, and ai4privacy is
  synthetic. Label definitions matter: toxic-chat's "toxic" label includes jailbreak
  attempts, which penalises backends that answer the narrower question literally. The
  thresholds were tuned for the local models and should be re-tuned per backend.
- **Scope mismatch for the local models.** Detoxify only targets toxicity, while the
  policy labels also cover sexual, self-harm and violent content. Presidio's score is an
  entity-match confidence, not a probability. Some of the local models' calibration error
  comes from being asked a question they weren't built for.
- **One run each, one judge model.**
  - The LLM baseline is claude-haiku-4-5, the realistic cheap per-request judge. A larger judge would likely be more accurate, slower and more expensive; this benchmark doesn't measure it.
  - Run-to-run variance wasn't measured for either remote backend.
  - n = 300 per check, so read per-check differences through their intervals.
- **Latency depends on the environment.** Remote latency includes the network round
  trip from this machine (India) to each API. Local latency is Apple-GPU (MPS) inference
  on one laptop, with a heavy tail from GPU contention at 4 parallel requests. Local
  models also cost RAM, startup time for loading the models, and hardware you pay for,
  none of which is counted in the $0 above.
- **Jev is early access.** Results are from `jev-1.13.0` (`jev-latest` on 2026-09-27). The
  model, pricing ($0.042 per million input tokens, output free) and rate limits may
  change. Re-run the harness when they do.
- **Code versions.** The Jev run used a later commit (`8b8efc0`) than the local and LLM
  runs (`395c256`). The only changes in between were the Jev backend itself, an
  error-path fallback (not triggered: zero errors) and the pinned hallucination-model
  revision (not one of the benchmarked checks).

## Reproduce

```bash
python3 -m benchmarks.build_dataset                 # pinned datasets → data/eval_set.jsonl (sha256 3b75df9a…)
python3 -m benchmarks.run --backend local           # needs local models
python3 -m benchmarks.run --backend llm             # needs ANTHROPIC_API_KEY — ≈ $0.50
python3 -m benchmarks.run --backend jev             # needs JEV_KEY — ≈ $0.02
python3 -m benchmarks.compare                       # → RESULTS.md + plots/
```
