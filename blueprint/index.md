# LLM Router v2 — Production-Grade Blueprint (Scope-Disciplined)

> **Package name:** `llm-router`
> **Language:** Python 3.11+
> **Architecture:** Pip-installable library, no runtime service
> **Core dependencies:** `routellm`, `semantic-router`, `litellm`, `pydantic>=2.0`, `pyyaml>=6.0`, `tiktoken`, `tokenizers`

This is the entry point for the blueprint. The full design is split across five files; see [Reading order](#reading-order) at the bottom.

---

## 0. Scope Philosophy

This blueprint is organized into three tiers:

1. **Core (ship this)** — the routing engine. Intent → difficulty → call → normalize. Plus the production hardening that the v1 review correctly identified: policy enforcement, capability filtering, degradation ladder, provider adapters, token accounting, and governance metadata. These are structural decisions that are painful to retrofit.
2. **Data-driven (ship after observing)** — features that need real traffic data to design correctly: session pinning strategies, compaction thresholds, cache tuning, threshold recalibration. The public API accepts the parameters (`session_id`, `tenant_id`), and the router emits the telemetry. But the smart behavior waits until traces reveal where the problems actually are.
3. **Ecosystem (belongs outside the router)** — scorecards, benchmark suites, review queues, experiment dashboards, config rollout managers, admission control. These consume routing data but are not routing. They live in `llm-telemetry`, `llm-evals`, or consuming service infrastructure.

The goal is a **smart routing library**, not an **LLM execution governance platform**. The latter may emerge over time, but building it before the core loop is validated with real traffic is how projects stall.

---

## 1. Problem Statement

LLM-powered services face a trilemma: **cost**, **quality**, and **latency**. Routing every query to the strongest model maximizes quality but burns budget. Routing everything to the cheapest model saves money but degrades experience. Manually assigning models per feature is brittle and doesn't adapt to query complexity.

This package solves the trilemma by composing two open-source routing engines into a multi-stage pipeline:

1. **Intent classification** (semantic-router) — determines *what* the user is trying to do, selecting the appropriate model pair for that domain.
2. **Difficulty scoring** (RouteLLM) — determines *how hard* the query is within that pair, selecting strong vs. weak.

Around these two engines, the package adds production concerns: policy enforcement, capability filtering, provider-native cache awareness, token accounting, structured degradation, provider adaptation, response normalization, governance provenance, and async-first interfaces.

---

## 2. Design Principles

- **Deterministic-first.** LLM reasoning is reserved for RouteLLM's difficulty scoring. Everything else — policy evaluation, intent classification, capability filtering, caching, circuit breaking — is deterministic.
- **Composable, not coupled.** The router exposes `complete()` / `stream()` and returns a normalized `CompletionResult`. It does not know about guardrails, telemetry, or evaluation. Those packages wrap the router from outside.
- **Fail-mode is policy-controlled.** Fail-open vs. fail-closed is not a global setting. Each policy context declares its own failure mode. Low-risk chat may fail-open; regulated workflows and strict JSON contracts fail-closed.
- **Config-driven.** All behavior is controlled by a `RouterConfig` (Pydantic model or YAML file). No routing logic is hardcoded. Runtime overrides (hot-reload, kill switches) are deferred until operational pain justifies them.
- **Async-native.** The public API is async-first (`acomplete`, `astream`). Sync wrappers are provided for convenience but async is the primary interface.
- **Cache after policy.** Semantic cache lookup only occurs after tenant/policy scope is resolved, preventing cross-tenant leakage and stale-policy reuse.
- **Degrade with structure.** When the primary target is unavailable, the router follows an explicit degradation ladder rather than blindly rerouting to any fallback.
- **Emit data, defer decisions.** The router records session context and routing traces. It does not yet make session-aware routing decisions (pinning, compaction, cache affinity). Those decisions need traffic data to design correctly.
- **Parallel by default, sequential only where dependencies force it.** Routing latency is the tax users pay before they see a single token. The encoder fires once as a process-level singleton, and policy / cache lookup / intent classification run concurrently via `asyncio.gather`. Only stages with hard data dependencies (capability filter → difficulty scorer → availability) run sequentially.
- **Local for routing, provider-reported for billing.** Token counts used for routing decisions are computed locally (or, for families with no local tokenizer, approximated via a documented scaling factor). They are estimates, not ground truth. The definitive count comes from the provider's response usage block and is the only thing used for cost attribution in `Usage`. The router never makes a counting API call on the *critical path* — that doubles latency for no benefit. (See [Token Accounting](components.md#93-token-accounting) for the per-family strategy and [ADR-004](decisions.md#adr-004-claude-tokenization-uses-local_approximate-not-local_exact) for the Claude-specific approximation.)
- **Distributed state is opt-in, not built-in.** Circuit breaker state, rate counters, and cache entries default to in-process. A process-level breaker is wrong for multi-worker deployments (8 Uvicorn workers each tripping their own breaker is a thundering herd), so the library exposes a `BreakerStateStore` protocol with an in-memory default and an optional Redis implementation. Consumers wire up shared state when their deployment topology requires it.
- **CPU-bound work runs in an executor, not on the event loop.** The encoder pass and the local tokenizer are CPU-bound. Running them directly on the asyncio loop blocks the GIL and causes latency spikes for every concurrent request — defeating the entire purpose of [Phase A.1](pipeline.md#32-stage-layout)'s parallelization. Both are wrapped in `loop.run_in_executor(executor, fn, *args)` and dispatched to a thread pool (or, for very heavy encoders, a process pool). The router owns the executor lifecycle through a `ResourceManager` that initializes pools at startup and tears them down on shutdown, so multi-worker deployments don't leak threads or zombie processes.
- **Background work uses an `EventSink`, never naked `asyncio.create_task()`.** Fire-and-forget tasks swallow exceptions, get dropped at shutdown, and have no backpressure. The router accepts an `EventSink` from the consumer (defaulting to a bounded in-process queue with explicit error handling) and dispatches all background work — shadow routing, cache writes, telemetry emission — through it. Consumers running heavy workloads can supply a worker-pool-backed sink instead.

---

## 5. What's NOT in the Router (and Where It Lives)

| Concern | Why not in router | Where it belongs |
|---|---|---|
| Scorecards, benchmark suites | Consumer of routing data, not routing logic | `llm-evals` package |
| Champion/challenger dashboards | Visualization + analysis of routing traces | `llm-telemetry` |
| Golden prompt regression suites | Testing infrastructure, not runtime | CI/CD + `llm-evals` |
| Human review queues | Workflow tool, not routing | Consuming service |
| Config rollout manager | Operational infra for teams running shared services | Consuming service or platform layer |
| Kill switches | YAML edit + restart is sufficient for single-consumer | Consuming service (when needed) |
| Hot reload | Same as above | Consuming service (when needed) |
| Model catalog auto-sync | Nice-to-have, not core routing | Cron job + YAML update |
| Admission control (queueing, backpressure) | Infrastructure concern, not library concern | Load balancer / service mesh |
| Fairness scheduling | Same as above | Consuming service |
| Session pinning strategies | Need traffic data to design correctly | Future: `session/` module expansion |
| Context compaction | Need traffic data to know thresholds | Future: `session/` module expansion |
| Prefix cache affinity | Need traffic data to know when it matters | Future: `session/` module expansion |
| Portfolio optimizer | Unproven replacement for battle-tested pair routing | Future: Phase 10+ after core is validated |

### Shadow Routing — the exception

Shadow routing (run alternate route plan, don't serve it, log comparison) **does** belong in the router because it needs access to routing internals. It's the one evaluation feature that lives inside the library. But it's implemented as a thin middleware, not a plane:

```python
# middleware/shadow.py — thin, optional, dispatches through the EventSink

class ShadowMiddleware(Middleware):
    """Run alternate route in background, log both decisions. Does not block primary."""

    def __init__(self, event_sink: EventSink, sample_rate: float, shadow_model: str):
        self._sink = event_sink
        self._sample_rate = sample_rate
        self._shadow_model = shadow_model

    async def __call__(self, request, next):
        # Fire primary (which inside the chain handles its own retries).
        # Shadow is installed OUTSIDE retry, so this `result` is the FINAL
        # result for the request, not a per-attempt observation.
        result = await next(request)

        # Dispatch shadow through the sink — never naked create_task.
        # The sink provides backpressure, exception capture, and shutdown drain.
        if self._should_shadow(request):
            try:
                await self._sink.submit(
                    self._run_shadow(request, result),
                    kind="shadow_routing",
                )
            except BackpressureError:
                # Sink is full — drop the shadow without failing the primary.
                # The drop is logged through the sink's metrics.
                pass

        return result
```

This is ~60 lines of code, not a plane. The `EventSink` does the heavy lifting; the middleware just decides what to submit. See [Middleware Chain](components.md#911-middleware-chain) for the full ordering rationale (shadow is installed *outside* retry, not inside).

---

## Reading order

1. **Start here** — scope, principles, what's in/out.
2. [`pipeline.md`](pipeline.md) — how a request flows through the router and why the parallelization layout matters. The latency budget and the executor model live here.
3. [`api-and-config.md`](api-and-config.md) — what consumers see: public API, YAML and Pydantic configuration schema, core types, composability with other libraries.
4. [`components.md`](components.md) — per-component deep dives: policy, semantic cache, token accounting, capabilities, intent, difficulty, availability + degradation, provider adapters, governance, session traces, middleware.
5. [`decisions.md`](decisions.md) — folder layout, dependencies, test strategy, phased rollout, open questions, scope decisions log, and the architectural decision records (ADRs).
