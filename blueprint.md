# LLM Router v2 — Production-Grade Blueprint (Scope-Disciplined)

> **Package name:** `llm-router`
> **Language:** Python 3.11+
> **Architecture:** Pip-installable library, no runtime service
> **Core dependencies:** `routellm`, `semantic-router`, `litellm`, `pydantic>=2.0`, `pyyaml>=6.0`, `tiktoken`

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
- **Local for routing, provider-reported for billing.** Token counts used for routing decisions are computed locally with `tiktoken` (`cl100k_base`). They are estimates, not ground truth. The definitive count comes from the provider's response usage block and is the only thing used for cost attribution in `Usage`. The router never makes a separate API call just to count tokens — that doubles latency for no benefit.
- **Distributed state is opt-in, not built-in.** Circuit breaker state, rate counters, and cache entries default to in-process. A process-level breaker is wrong for multi-worker deployments (8 Uvicorn workers each tripping their own breaker is a thundering herd), so the library exposes a `BreakerStateStore` protocol with an in-memory default and an optional Redis implementation. Consumers wire up shared state when their deployment topology requires it.
- **CPU-bound work runs in an executor, not on the event loop.** The encoder pass and the local tokenizer are CPU-bound. Running them directly on the asyncio loop blocks the GIL and causes latency spikes for every concurrent request — defeating the entire purpose of Phase A.1's parallelization. Both are wrapped in `loop.run_in_executor(executor, fn, *args)` and dispatched to a thread pool (or, for very heavy encoders, a process pool). The router owns the executor lifecycle through a `ResourceManager` that initializes pools at startup and tears them down on shutdown, so multi-worker deployments don't leak threads or zombie processes.
- **Background work uses an `EventSink`, never naked `asyncio.create_task()`.** Fire-and-forget tasks swallow exceptions, get dropped at shutdown, and have no backpressure. The router accepts an `EventSink` from the consumer (defaulting to a bounded in-process queue with explicit error handling) and dispatches all background work — shadow routing, cache writes, telemetry emission — through it. Consumers running heavy workloads can supply a worker-pool-backed sink instead.

---

## 3. Routing Pipeline

The pipeline is **NOT linear**. Routing latency is dominated by the encoder pass and the difficulty scorer, so anything that can run concurrently does. The shared encoder fires exactly once per request and its embedding is fanned out to cache lookup, intent classification, and the local token estimator in parallel.

### 3.1 Latency Budget (Why Parallelization Matters)

A naive linear pipeline with embedding ~50ms, RouteLLM scoring ~100ms, and ~10ms each for policy/filter/availability/tokenization adds **190ms+ of TTFT overhead before the LLM is even called**. That tax is unacceptable for chat workloads.

The two-phase layout below brings routing overhead to roughly:

```
phase_a_1 = max(policy_eval, encoder_pass, multi_family_tokens)  # ~50ms (encoder dominant)
phase_a_2 = max(cache_lookup, intent_classifier)                 # ~5-15ms
phase_b   = token_lookup(O(1)) + capability_filter
          + difficulty_score + availability_check + adapter      # ~105ms (scorer dominant)

total ≈ 50 + 15 + 105 = ~170ms in the cache-miss case
total ≈ 50 + 5  = ~55ms in the cache-hit case
```

The cache-hit case is where parallelization pays off most: a hit at Phase A.2 returns in under 60ms instead of walking the full pipeline. The cache-miss case is dominated by the difficulty scorer, which we cannot avoid without giving up the routing quality it provides. Tokenization is no longer on the critical path — it shares wall-clock time with the encoder in A.1, and Phase B reduces to a dict lookup.

### 3.2 Stage Layout

```
User query + messages + context
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE A.1 — FULLY CONCURRENT (asyncio.gather)                  │
│                                                                  │
│  Three computations with no shared dependencies fire at once.   │
│                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌─────────────────┐    │
│  │ Stage 0:       │  │ Encoder pass    │  │ Multi-family    │    │
│  │ Policy eval    │  │ (singleton,     │  │ token counts    │    │
│  │                │  │  fires once)    │  │                 │    │
│  │ Tenant rules   │  │                 │  │ Compute counts  │    │
│  │ Residency      │  │ Produces ONE    │  │ for ALL         │    │
│  │ Budget         │  │ embedding,      │  │ configured      │    │
│  │ Failure mode   │  │ consumed by     │  │ tokenizer       │    │
│  │                │  │ A.2 stages.     │  │ families        │    │
│  │ → PolicyDecn   │  │                 │  │ concurrently    │    │
│  │                │  │ → embedding     │  │ (cl100k_base,   │    │
│  │                │  │                 │  │ o200k_base,     │    │
│  │                │  │                 │  │ claude, llama). │    │
│  │                │  │                 │  │ Phase B will    │    │
│  │                │  │                 │  │ pick the right  │    │
│  │                │  │                 │  │ one in O(1).    │    │
│  │                │  │                 │  │                 │    │
│  │                │  │                 │  │ → MultiFamily   │    │
│  │                │  │                 │  │   TokenMap      │    │
│  └────────┬───────┘  └────────┬────────┘  └────────┬────────┘    │
│           │                   │                    │              │
└───────────┼───────────────────┼────────────────────┼──────────────┘
            │                   │                    │
            │   ┌───────────────┘                    │
            │   │                                    │
            ▼   ▼                                    │
┌─────────────────────────────────────────────────────────────────┐
│  PHASE A.2 — CONCURRENT, GATED ON ENCODER (asyncio.gather)      │
│                                                                  │
│  Both stages need the embedding from A.1. They run in parallel  │
│  with each other, but both wait for the encoder to finish.      │
│                                                                  │
│  ┌─────────────────────────┐  ┌─────────────────────────┐       │
│  │ Stage 1:                 │  │ Stage 2:                 │       │
│  │ Cache lookup             │  │ Intent classifier        │       │
│  │                          │  │                          │       │
│  │ Pre-filtered vector      │  │ Reuses the embedding,    │       │
│  │ search (tenant_id +      │  │ classifies into intent,  │       │
│  │ policy_version applied   │  │ maps to RouteLLM pair    │       │
│  │ INSIDE the index query,  │  │ and threshold.           │       │
│  │ never as post-filter).   │  │                          │       │
│  │                          │  │ → IntentResult           │       │
│  │ → CacheHit | None        │  │                          │       │
│  └──────────┬───────────────┘  └──────────┬───────────────┘       │
│             │                              │                       │
└─────────────┼──────────────────────────────┼──────────────────────┘
              │                              │
   ┌──────────┴────────┐                     │
   │ Cache hit path:    │                    │
   │ if Stage 1 hits    │                    │
   │ AND Stage 0 allows │                    │
   │ AND freshness OK,  │                    │
   │ short-circuit.     │                    │
   │ Cancel Stage 2.    │                    │
   │ Skip Phase B.      │                    │
   └────────────────────┘                    │
                                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE B — SEQUENTIAL                                            │
│                                                                  │
│  ┌─────────────────────────┐                                    │
│  │  Token Estimate Lookup   │  O(1) dict lookup against the     │
│  │                          │  MultiFamilyTokenMap from A.1.    │
│  │                          │  Picks the count for the          │
│  │                          │  tokenizer family of the strong   │
│  │                          │  model in the chosen pair.        │
│  │                          │  No re-tokenization happens here. │
│  └────────┬─────────────────┘                                    │
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────────────┐                                    │
│  │  Capability Filter       │  Combines PolicyDecision +        │
│  │                          │  refined TokenEstimate +          │
│  │                          │  request feature requirements.    │
│  │                          │  Matches structured tool          │
│  │                          │  capabilities, not just boolean.  │
│  └────────┬─────────────────┘                                    │
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────────────┐                                    │
│  │  Stage 3: Difficulty     │  RouteLLM scores within the pair  │
│  │  (HOW HARD)              │  selected by Stage 2.             │
│  └────────┬─────────────────┘                                    │
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────────────┐                                    │
│  │  Stage 4: Availability   │  Circuit breaker + rate monitor.  │
│  │  + Degradation Ladder    │  Walks the ladder if primary is   │
│  │                          │  down. fail_closed stops at the   │
│  │                          │  contract boundary.                │
│  └────────┬─────────────────┘                                    │
└───────────┼─────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│  Provider Adapter        │  Transform request → provider format.
│                          │  - Tool schema normalization
│                          │  - Structured output enforcement
│                          │  - Provider-native cache hints
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  LLM Call                │  Provider call via LiteLLM.
│  (wrapped by middleware) │  Middleware: timeout → retry → call.
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Response                │  Normalize → CompletionResult.
│  Normalization           │  Use provider-reported usage for
│                          │  billing. Attach routing metadata
│                          │  + provenance. Store in cache if
│                          │  eligible. Record session trace.
└──────────┬──────────────┘
           │
           ▼
  CompletionResult returned to caller
```

### 3.3 Concurrency Rules

- **The encoder is a process-level singleton.** It fires exactly once per request. Computing the embedding twice is the single biggest avoidable cost in the pipeline.
- **Phase A.1 is fully concurrent.** Policy eval, encoder pass, and multi-family tokenization share no dependencies and run in parallel via `asyncio.gather`.
- **Tokenization is computed for every configured family in A.1, not just the default.** Tokenizers are cheap (~1ms each on a normal chat message), and we know all the configured model families at config time. Computing counts for all of them concurrently with the encoder turns the Phase B "refinement" into a zero-latency `dict[family] → count` lookup. The cost is more CPU work for tokenizer families that won't be selected; the savings is ~10ms of sequential wall-clock time on every routing decision. For 4 configured families, this is a clear win.
- **Phase A.2 is concurrent but gated.** Cache lookup and intent classification both need the embedding. They run in parallel with each other, but both must wait for A.1's encoder pass to complete. Cache lookup is NOT independent of the encoder — there is no way to do semantic vector search without the query vector. (An exact-match hash cache could run in A.1, but the library does not implement one in v1.)
- **Cache short-circuits Phase B.** If Stage 1 returns a hit, Stage 0 allows it, and the freshness requirement is met, the router cancels any in-flight A.2 work and returns the cached response without entering Phase B.
- **Phase B is sequential because dependencies are real.** The token estimate is now an O(1) lookup (no recompute). Capability filter needs the policy decision AND the looked-up token count for the chosen family. Difficulty scorer needs the intent. Availability check needs the selected model.
- **`asyncio.gather` with `asyncio.shield`** is the implementation primitive for cancellation safety on cache short-circuit.

### 3.4 Executor Model (CPU-Bound Work Off the Loop)

`asyncio.gather` does NOT make CPU-bound work concurrent. If the encoder pass blocks for 50ms on the event loop, every other coroutine in the process — including ongoing LLM streams for other requests — is frozen for 50ms. The "parallelization" claim of Phase A.1 is meaningless without explicit executor offloading.

**Embedding provider abstraction (memory pressure matters):**

A common production failure is loading a large local transformer model (e.g., BGE-large at ~1.5GB) into every Uvicorn or Gunicorn worker. With 8 workers, that's 12GB of RAM consumed by routing alone, before the application has done any work. For larger encoders or more workers, this becomes the dominant memory cost in the deployment.

The router does not assume the encoder is local. The `EmbeddingProvider` protocol has three implementations:

```python
class EmbeddingProvider(Protocol):
    """
    Source of query embeddings. Local model, remote API, or sidecar service.
    The router never instantiates encoders directly — it always goes through
    this protocol.
    """
    async def encode(self, text: str) -> list[float]: ...
    async def encode_batch(self, texts: list[str]) -> list[list[float]]: ...
    def dimension(self) -> int: ...
    def name(self) -> str: ...
    async def close(self) -> None: ...


class LocalEmbeddingProvider(EmbeddingProvider):
    """
    In-process local model (sentence-transformers, HuggingFace, etc).
    Wraps the model in run_in_executor to avoid blocking the event loop.

    Memory cost: ~1 model-size per worker process. Use only for small models
    (under ~200MB) or single-worker deployments.
    """
    def __init__(self, model_name: str, executor: Executor):
        self._model = SentenceTransformer(model_name)
        self._executor = executor

    async def encode(self, text: str) -> list[float]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._model.encode, text)


class RemoteAPIEmbeddingProvider(EmbeddingProvider):
    """
    Cloud embedding API (OpenAI, Cohere, Voyage, etc).

    Memory cost: zero. The model lives in the provider's infrastructure.
    Latency cost: ~30-80ms per call vs. ~5-20ms for a local small model.
    Pricing: per-token billing.

    Best for: production deployments with multiple workers, large encoders,
    or memory-constrained environments.
    """
    def __init__(self, api_url: str, api_key: str, model_name: str):
        self._client = httpx.AsyncClient(...)
        self._model_name = model_name


class SidecarEmbeddingProvider(EmbeddingProvider):
    """
    Local sidecar service running a shared embedding server (e.g., HuggingFace
    Text Embeddings Inference, BentoML, vLLM, ONNX Runtime Server).

    Memory cost: 1 model-size for the entire deployment, shared across all
    workers and even across multiple application processes.
    Latency cost: ~5-15ms (loopback HTTP).

    Best for: production deployments using larger encoders that need to
    amortize the model load across workers without paying per-token API fees.
    """
    def __init__(self, sidecar_url: str, model_name: str):
        self._client = httpx.AsyncClient(base_url=sidecar_url, ...)
        self._model_name = model_name
```

**Memory cost guidance:**

| Provider type | Memory per worker | Latency | When to use |
|---|---|---|---|
| `LocalEmbeddingProvider` | full model size | ~5-20ms | Single worker, dev/test, small models (<200MB) |
| `SidecarEmbeddingProvider` | ~0 | ~5-15ms | Multi-worker, larger models, no per-call cost |
| `RemoteAPIEmbeddingProvider` | ~0 | ~30-80ms | Multi-worker, smallest deployment, willing to pay per-token |

The default in `config.example.yaml` is `LocalEmbeddingProvider` with `all-MiniLM-L6-v2` (~80MB), which is fine for development and small deployments. Production configurations are expected to switch to a sidecar or API provider as soon as the deployment has more than one worker.

**ResourceManager:**

The `ResourceManager` owns the lifecycle of the embedding provider, the tokenizer pool, and the executors. It does NOT instantiate embedding models directly — it accepts an `EmbeddingProvider` instance and manages its lifetime:

```python
class ResourceManager:
    """
    Owns the lifecycle of CPU-bound resources: embedding provider,
    tokenizer pool, and the executors that dispatch work to them.
    Initialized at router startup, torn down on shutdown. Multi-worker
    deployments instantiate one ResourceManager per worker process.
    """
    def __init__(self, config: ResourceConfig, embedding_provider: EmbeddingProvider) -> None:
        # Thread pool for tokenizers and lightweight CPU work.
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=config.cpu_executor_workers,
            thread_name_prefix="llm-router-cpu",
        )
        self._embedding_provider = embedding_provider
        self._tokenizer_registry = TokenizerRegistry(config.model_catalog)

    async def encode(self, text: str) -> list[float]:
        # Delegates to the provider — could be local (executor-wrapped),
        # sidecar (HTTP), or remote API (HTTP).
        return await self._embedding_provider.encode(text)

    async def count_tokens_all_families(self, text: str) -> MultiFamilyTokenMap:
        loop = asyncio.get_running_loop()
        families = self._tokenizer_registry.families()
        tasks = [
            loop.run_in_executor(
                self._cpu_executor,
                self._tokenizer_registry.for_family(f).count,
                text,
            )
            for f in families
        ]
        counts = await asyncio.gather(*tasks)
        return MultiFamilyTokenMap(
            counts={f: TokenEstimate(...) for f, c in zip(families, counts)},
            families_computed=tuple(families),
        )

    async def shutdown(self) -> None:
        self._cpu_executor.shutdown(wait=True, cancel_futures=False)
        await self._embedding_provider.close()
```

**Pool sizing rules:**

- **Thread pool** for tokenizers and lightweight encoders. Tokenizers are nearly free (~1ms), and small embedding models are fast enough that thread overhead is negligible.
- **Process pool** is opt-in for deployments using larger LOCAL encoders (multi-hundred-MB transformer models). Most deployments using larger encoders should use a sidecar provider instead, which sidesteps the GIL entirely without paying inter-process serialization cost.
- **Pool sharing across requests is intentional.** A single 32-thread pool serving 1000 concurrent requests is fine; tokenizer calls queue up but never block the event loop.

**Lifecycle:**

The `ResourceManager` is created when the router is built and lives as long as the router. Consumers using FastAPI's lifespan hook (or equivalent) attach `await router.shutdown()` to the shutdown event. Workers spawned by Uvicorn or Gunicorn get one `ResourceManager` per worker process; the manager does not share state across workers (the embedding provider may share state externally, e.g., a sidecar serves all workers).

Failing to call `shutdown()` on process exit leaks executor threads and, with process pools or HTTP clients, can leave zombie connections. The router logs a warning if the manager is garbage-collected without `shutdown()` having been called.

### 3.5 Background Work and Shadow Routing

Naked `asyncio.create_task(coro)` is forbidden inside the router for any background work. The reasons:

1. **Exceptions are swallowed.** If the task raises, asyncio logs a warning and drops the result. Nothing in the consumer's logging pipeline ever sees the failure.
2. **Tasks are dropped at shutdown.** When the event loop closes, in-flight `create_task` work is cancelled without finalization. Cache writes are lost. Telemetry events vanish.
3. **No backpressure.** A flood of background work (e.g., a burst of cache writes during a traffic spike) can exhaust memory because nothing limits the queue depth.

The router accepts an `EventSink` from the consumer:

```python
class EventSink(Protocol):
    """
    Backpressure-aware sink for fire-and-forget work. The router dispatches
    cache writes, telemetry events, and shadow routing requests through
    this protocol. The consumer chooses the execution model.
    """
    async def submit(self, work: Awaitable[None], *, kind: str) -> None:
        """
        Submit a unit of background work. May raise BackpressureError if
        the sink's queue is full — the router treats this as a recoverable
        condition and logs the dropped work without failing the request.
        """
        ...

    async def drain(self, timeout_seconds: float) -> None:
        """Wait for in-flight work to complete during shutdown."""
        ...
```

**Default implementation: `BoundedQueueEventSink`**

- A bounded asyncio queue (default capacity 1000).
- A small pool of worker coroutines drains the queue.
- Exceptions in background work are caught, logged with the `kind` label, and reported through a counter exposed in routing telemetry.
- On `drain()`, the sink waits for the queue to empty or the timeout to expire, whichever comes first.

**Heavy workloads** can supply a worker-pool-backed sink, a Celery dispatcher, or any other backpressure-aware mechanism. The router doesn't care, as long as the protocol is honored.

**Shadow routing dispatches through the sink.** The middleware no longer calls `asyncio.create_task` directly:

```python
class ShadowMiddleware:
    def __init__(self, event_sink: EventSink, ...):
        self._sink = event_sink

    async def __call__(self, request, next):
        result = await next(request)
        if self._should_shadow(request):
            await self._sink.submit(
                self._run_shadow(request, result),
                kind="shadow_routing",
            )
        return result
```

---

## 4. Folder Structure

```
llm-router/
├── pyproject.toml
├── README.md
├── config.example.yaml
│
├── src/
│   └── llm_router/
│       ├── __init__.py                  # Public API surface
│       ├── py.typed                     # PEP 561 marker
│       │
│       ├── router.py                    # Router class — composition root
│       ├── config.py                    # RouterConfig and sub-models (Pydantic)
│       ├── types.py                     # CompletionResult, StreamChunk, RoutingDecision, Usage
│       ├── exceptions.py               # RouterError hierarchy
│       │
│       ├── common/                      # Cross-cutting infrastructure (NEW)
│       │   ├── __init__.py
│       │   ├── resource_manager.py     # ResourceManager: executors + lifecycle
│       │   ├── embedding_provider.py   # EmbeddingProvider protocol + implementations
│       │   ├── event_sink.py          # EventSink protocol + BoundedQueueEventSink
│       │   └── exceptions.py          # BackpressureError, ResourceLeakWarning, ...
│       │
│       ├── policy/                      # Stage 0 — Policy enforcement
│       │   ├── __init__.py
│       │   ├── engine.py               # PolicyEngine: evaluates all policy rules
│       │   ├── types.py                # PolicyDecision, FailureMode
│       │   ├── tenant.py              # Tenant-level allow/deny, tier
│       │   ├── residency.py           # Data residency / region constraints
│       │   └── budget.py              # Per-request budget enforcement
│       │
│       ├── cache/                       # Stage 1 — Semantic response cache
│       │   ├── __init__.py
│       │   ├── semantic_cache.py        # Embedding-based similarity lookup
│       │   ├── cache_store.py           # Abstract store + in-memory default
│       │   ├── ttl.py                   # TTL and invalidation policies
│       │   └── scoping.py             # Tenant/policy-scoped cache keys
│       │
│       ├── token_accounting/            # Token counting + budget
│       │   ├── __init__.py
│       │   ├── counter.py             # TokenCounter: provider-native or local
│       │   ├── budget.py              # TokenEstimate: input/output/headroom (per-family)
│       │   └── estimator.py           # tiktoken-based fallback
│       │
│       ├── capabilities/                # Pre-filter — Model capability registry
│       │   ├── __init__.py
│       │   ├── registry.py             # ModelCapability dataclass + registry
│       │   ├── requirements.py         # RequestRequirements extractor
│       │   └── filter.py               # Filter eligible models
│       │
│       ├── intent/                      # Stage 2 — semantic-router integration
│       │   ├── __init__.py
│       │   ├── classifier.py           # Wraps SemanticRouter, returns IntentResult
│       │   ├── intent_config.py        # Intent definitions
│       │   └── sync.py                 # Route index sync management
│       │
│       ├── difficulty/                  # Stage 3 — RouteLLM integration
│       │   ├── __init__.py
│       │   ├── scorer.py               # Wraps RouteLLM Controller
│       │   ├── pair_manager.py         # Manages Controller instances per intent
│       │   └── calibration.py          # Threshold tuning utilities
│       │
│       ├── availability/               # Stage 4 — Provider health + degradation
│       │   ├── __init__.py
│       │   ├── circuit_breaker.py      # State machine logic (transport-agnostic)
│       │   ├── rate_monitor.py         # RPM/TPM tracking, proactive rerouting
│       │   ├── fallback_map.py         # Provider → fallback mappings
│       │   ├── degradation.py         # 5-level degradation ladder
│       │   └── stores/                 # State storage backends (NEW)
│       │       ├── __init__.py
│       │       ├── base.py            # BreakerStateStore + RateMonitorStore protocols
│       │       ├── in_memory.py       # InMemoryBreakerStore (default)
│       │       ├── redis.py           # RedisBreakerStore (sync writes)
│       │       └── hybrid.py          # HybridBreakerStore (local read + async sync)
│       │
│       ├── providers/                   # Provider adapters + normalization
│       │   ├── __init__.py
│       │   ├── base_adapter.py        # ProviderAdapter protocol
│       │   ├── openai_adapter.py      # OpenAI-specific transforms
│       │   ├── anthropic_adapter.py   # Anthropic-specific transforms + cache_control
│       │   ├── ollama_adapter.py      # Ollama-specific transforms
│       │   ├── normalizer.py           # Response → CompletionResult
│       │   ├── model_catalog.py        # Static model catalog
│       │   └── contracts/             # Output contract enforcement
│       │       ├── __init__.py
│       │       ├── tool_schema.py     # Tool schema normalization
│       │       ├── json_contract.py   # Structured output validation
│       │       └── stream_contract.py # Streaming recovery
│       │
│       ├── governance/                  # Provenance + decision logging
│       │   ├── __init__.py
│       │   └── provenance.py          # RoutingProvenance record
│       │
│       ├── session/                     # Session trace recording (data only)
│       │   ├── __init__.py
│       │   └── trace.py               # Record session context for analysis
│       │                               # NO decision-making logic yet
│       │
│       └── middleware/                  # Cross-cutting (wraps LLM call)
│           ├── __init__.py
│           ├── base.py                  # Middleware ABC
│           ├── retry.py                # Exponential backoff
│           ├── timeout.py             # Per-call timeout
│           └── shadow.py              # ShadowMiddleware (dispatches via EventSink)
│
└── tests/
    ├── conftest.py
    ├── test_router.py
    ├── test_config.py
    ├── policy/
    │   ├── test_engine.py
    │   ├── test_tenant.py
    │   └── test_budget.py
    ├── cache/
    │   ├── test_semantic_cache.py
    │   └── test_scoping.py
    ├── token_accounting/
    │   └── test_counter.py
    ├── capabilities/
    │   ├── test_registry.py
    │   └── test_filter.py
    ├── intent/
    │   └── test_classifier.py
    ├── difficulty/
    │   ├── test_scorer.py
    │   └── test_calibration.py
    ├── availability/
    │   ├── test_circuit_breaker.py
    │   ├── test_rate_monitor.py
    │   └── test_degradation.py
    ├── providers/
    │   ├── test_openai_adapter.py
    │   ├── test_anthropic_adapter.py
    │   └── test_contracts.py
    └── middleware/
        └── test_retry.py
```

**Module count: ~28** (vs. v1's ~20, vs. over-scoped v2's ~42+).

The 8 new modules over v1 are all structural decisions that are painful to retrofit: policy engine, cache scoping, token accounting, degradation ladder, provider adapters, output contracts, provenance, and session traces. Everything else is deferred.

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
        # Fire primary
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

This is ~60 lines of code, not a plane. The `EventSink` does the heavy lifting; the middleware just decides what to submit.

---

## 6. Public API

### 6.1 Initialization

```python
from llm_router import create_router, RouterConfig

# From YAML
config = RouterConfig.from_yaml("router.yaml")
router = create_router(config)

# Or inline
router = create_router(RouterConfig(
    intents={...},                        # dict[str, IntentConfig], not list
    providers={...},
    models={...},
    cache=CacheConfig(enabled=True, soft_ttl_seconds=3600),
    policies=PolicyConfig(default_failure_mode="fail_open"),
))
```

### 6.2 Completion

```python
result = await router.acomplete(
    messages=[{"role": "user", "content": "Refactor this function to use async/await"}],
    requirements={"tools": False, "vision": False},
    session_id="conv-123",           # optional — recorded in traces, no routing effect yet
    tenant_id="acme-corp",           # optional — activates tenant policy
)

result.content          # str
result.model            # str — actual model used
result.routing          # RoutingDecision — full routing trace
result.usage            # Usage — tokens in/out, estimated cost
result.provenance       # RoutingProvenance — audit-grade record
```

### 6.3 Streaming

```python
async for chunk in router.astream(messages=[...]):
    chunk.delta         # str
    chunk.model         # str
    chunk.done          # bool
```

### 6.4 Model Override

```python
# Bypass routing — policy enforcement still runs
result = await router.acomplete(
    messages=[...],
    model="anthropic/claude-opus-4-20250414",
)
```

### 6.5 Routing Inspection (Dry-Run)

```python
decision = await router.aroute(messages=[...], tenant_id="acme-corp")

decision.intent              # "code_generation" | "chitchat" | ...
decision.intent_confidence   # 0.0–1.0
decision.difficulty_score    # 0.0–1.0
decision.selected_model      # "anthropic/claude-sonnet-4-20250514"
decision.reason              # human-readable trace
decision.cache_hit           # bool
decision.degradation_level   # 0 = primary, 1-5 = ladder position
decision.token_map           # MultiFamilyTokenMap (all configured families)
decision.selected_family_estimate  # TokenEstimate for the chosen model's family
decision.provenance          # RoutingProvenance
```

---

## 7. Configuration Schema

### 7.1 YAML Structure

```yaml
# router.yaml

encoder:
  # Embedding provider. Three options:
  #   - local:   in-process model. Memory cost = model size * num_workers.
  #              Default for dev. AVOID for multi-worker production.
  #   - sidecar: shared HTTP service (HF TEI, BentoML, etc).
  #              Memory cost ≈ 0. Recommended for multi-worker prod.
  #   - remote:  cloud API (OpenAI, Cohere, Voyage). Per-token cost.
  type: "local"
  model: "sentence-transformers/all-MiniLM-L6-v2"
  # sidecar_url: "http://embeddings:8080"
  # api_url: "https://api.openai.com/v1/embeddings"
  # api_key_env: "OPENAI_API_KEY"
  # remote_model: "text-embedding-3-small"

# --- POLICY ---
policies:
  default_failure_mode: "fail_open"
  tenants:
    acme-corp:
      allowed_providers: ["anthropic", "openai"]
      denied_models: []
      region: "us"
      compliance_class: "regulated"
      failure_mode: "fail_closed"
      max_cost_per_request: 1.00
      budget_enforcement: "admission"     # reject before call if estimate exceeds limit
    general:
      allowed_providers: null
      region: null
      compliance_class: "general"
      failure_mode: "fail_open"
      budget_enforcement: "soft"          # log drift, do not block

# --- CACHE (scoped + freshness-aware) ---
cache:
  enabled: true
  soft_ttl_seconds: 3600                  # served if no max_age constraint or constraint allows
  hard_ttl_seconds: 86400                 # evicted entirely after this
  similarity_threshold: 0.95
  max_entries: 10000
  scope_by_tenant: true
  scope_by_policy_version: true
  invalidation_on_model_version_change: "soft"  # soft | hard | none
  default_max_age_seconds: null           # null = caller specifies per-request

# --- TOKEN ACCOUNTING ---
# Routing-time estimates only. Definitive counts come from provider responses.
# The router never calls a counting API before inference (doubles latency).
token_accounting:
  routing_encoder: "cl100k_base"          # tiktoken encoder for local estimation
  reasoning_headroom_ratio: 0.15
  max_output_reservation: 4096
  context_safety_margin: 0.90             # filter rejects > 90% of context window
  log_estimate_drift: true                # alert when estimate vs actual diverges

# --- PROVIDERS ---
providers:
  anthropic:
    api_key_env: "ANTHROPIC_API_KEY"
    region: "us"
    supports_prompt_caching: true
    rate_limits:
      rpm: 4000
      tpm: 400000
    circuit_breaker:
      failure_threshold: 5
      recovery_timeout: 30

  openai:
    api_key_env: "OPENAI_API_KEY"
    region: "us"
    supports_prompt_caching: true
    rate_limits:
      rpm: 10000
      tpm: 2000000
    circuit_breaker:
      failure_threshold: 5
      recovery_timeout: 30

  ollama:
    base_url: "http://localhost:11434"
    region: "local"
    supports_prompt_caching: false
    circuit_breaker:
      failure_threshold: 3
      recovery_timeout: 10

# --- MODELS ---
# Each model declares its tokenizer (required) and structured tool capability.
models:
  anthropic/claude-opus-4-20250414:
    provider: anthropic
    context_window: 200000
    supports_vision: true
    tool_capability:
      format: "anthropic_tools"
      parallel_tool_calls: true
      streaming_tool_calls: true
    supports_structured_output: true
    supports_prompt_caching: true
    cost_per_1k_input: 0.015
    cost_per_1k_output: 0.075
    cost_per_1k_cached_input: 0.0075
    model_family: "claude"
    contract_class: "tier_1"
    tokenizer: "claude"

  anthropic/claude-sonnet-4-20250514:
    provider: anthropic
    context_window: 200000
    supports_vision: true
    tool_capability:
      format: "anthropic_tools"
      parallel_tool_calls: true
      streaming_tool_calls: true
    supports_structured_output: true
    supports_prompt_caching: true
    cost_per_1k_input: 0.003
    cost_per_1k_output: 0.015
    cost_per_1k_cached_input: 0.0015
    model_family: "claude"
    contract_class: "tier_1"
    tokenizer: "claude"

  anthropic/claude-haiku-4-5-20251001:
    provider: anthropic
    context_window: 200000
    supports_vision: true
    tool_capability:
      format: "anthropic_tools"
      parallel_tool_calls: true
      streaming_tool_calls: true
    supports_structured_output: true
    supports_prompt_caching: true
    cost_per_1k_input: 0.0008
    cost_per_1k_output: 0.004
    cost_per_1k_cached_input: 0.0004
    model_family: "claude"
    contract_class: "tier_2"
    tokenizer: "claude"

  openai/gpt-4o:
    provider: openai
    context_window: 128000
    supports_vision: true
    tool_capability:
      format: "openai_tools"
      parallel_tool_calls: true
      streaming_tool_calls: true
    supports_structured_output: true
    supports_prompt_caching: true
    cost_per_1k_input: 0.0025
    cost_per_1k_output: 0.01
    cost_per_1k_cached_input: 0.00125
    model_family: "gpt"
    contract_class: "tier_1"
    tokenizer: "o200k_base"

  openai/gpt-4o-mini:
    provider: openai
    context_window: 128000
    supports_vision: true
    tool_capability:
      format: "openai_tools"
      parallel_tool_calls: true
      streaming_tool_calls: true
    supports_structured_output: true
    supports_prompt_caching: true
    cost_per_1k_input: 0.00015
    cost_per_1k_output: 0.0006
    cost_per_1k_cached_input: 0.000075
    model_family: "gpt"
    contract_class: "tier_2"
    tokenizer: "o200k_base"

  ollama/deepseek-coder-v2:
    provider: ollama
    context_window: 128000
    supports_vision: false
    tool_capability:
      format: "none"
    supports_structured_output: false
    supports_prompt_caching: false
    cost_per_1k_input: 0.0
    cost_per_1k_output: 0.0
    model_family: "deepseek"
    contract_class: "tier_3"
    tokenizer: "deepseek"

  ollama/llama3:
    provider: ollama
    context_window: 8192
    supports_vision: false
    tool_capability:
      format: "prompt_injected"
      parallel_tool_calls: false
      streaming_tool_calls: false
      max_tools_per_request: 4
    supports_structured_output: false
    supports_prompt_caching: false
    cost_per_1k_input: 0.0
    cost_per_1k_output: 0.0
    model_family: "llama"
    contract_class: "tier_3"
    tokenizer: "llama3"

# --- INTENTS ---
intents:
  code_generation:
    utterances:
      - "write a function that"
      - "refactor this code to"
      - "implement a class for"
      - "fix the bug in this"
      - "create a REST endpoint"
      - "write unit tests for"
      - "optimize this query"
      - "convert this to TypeScript"
    strong: "anthropic/claude-sonnet-4-20250514"
    weak: "ollama/deepseek-coder-v2"
    router: "mf"
    threshold: 0.12
    fallback_strong: "openai/gpt-4o"
    fallback_weak: "openai/gpt-4o-mini"

  creative_writing:
    utterances:
      - "write a story about"
      - "draft a blog post"
      - "compose an email to"
      - "create a product description"
      - "write marketing copy"
      - "help me with this essay"
    strong: "anthropic/claude-opus-4-20250414"
    weak: "anthropic/claude-haiku-4-5-20251001"
    router: "bert"
    threshold: 0.08
    fallback_strong: "openai/gpt-4o"
    fallback_weak: "openai/gpt-4o-mini"

  data_analysis:
    utterances:
      - "analyze this dataset"
      - "what trends do you see"
      - "calculate the correlation"
      - "summarize these numbers"
      - "create a pivot table"
      - "run a regression on"
    strong: "openai/gpt-4o"
    weak: "openai/gpt-4o-mini"
    router: "mf"
    threshold: 0.15
    fallback_strong: "anthropic/claude-sonnet-4-20250514"
    fallback_weak: "anthropic/claude-haiku-4-5-20251001"

  chitchat:
    utterances:
      - "how are you"
      - "what's up"
      - "tell me a joke"
      - "good morning"
      - "thanks for your help"
    strong: null
    weak: "ollama/llama3"
    router: null
    fallback_weak: "anthropic/claude-haiku-4-5-20251001"

  default:
    strong: "anthropic/claude-sonnet-4-20250514"
    weak: "anthropic/claude-haiku-4-5-20251001"
    router: "mf"
    threshold: 0.05
    fallback_strong: "openai/gpt-4o"
    fallback_weak: "openai/gpt-4o-mini"

# --- AVAILABILITY (distributed state opt-in) ---
availability:
  breaker_store: "in_memory"              # in_memory | redis
  rate_monitor_store: "in_memory"         # in_memory | redis
  redis_url: null                         # required if either store is "redis"

# --- DEGRADATION LADDER ---
degradation:
  levels:
    - name: "same_model_alt_deployment"
      preserves_contract: true
    - name: "same_family_same_contract"
      preserves_contract: true
    - name: "same_intent_rescore"
      preserves_contract: false
    - name: "emergency_fallback"
      preserves_contract: false
    - name: "fail"
      preserves_contract: false

# --- SHADOW (optional, thin) ---
shadow:
  enabled: false
  sample_rate: 0.05
  shadow_model: "openai/gpt-4o"

# --- MIDDLEWARE ---
middleware:
  retry:
    max_attempts: 3
    backoff_base: 1.0
    backoff_multiplier: 2.0
    retryable_status_codes: [429, 500, 502, 503, 504]
    retry_partial_streams: false          # never retry a partially-emitted stream
  timeout:
    # Per-attempt
    connect_timeout: 5.0
    attempt_read_timeout: 60.0
    attempt_stream_timeout: 180.0
    # Global SLA — total budget across attempts and degradation
    global_request_timeout: 120.0
    global_stream_timeout: 300.0
```

### 7.2 Pydantic Models

```python
# config.py

from pydantic import BaseModel, Field
from typing import Literal
import yaml


class EmbeddingProviderConfig(BaseModel):
    """
    How the router obtains query embeddings. Three modes:
      - local:   in-process model, ~1.5GB per worker for BGE-large
      - sidecar: shared embedding service (HF TEI, BentoML, etc), ~0 per worker
      - remote:  cloud API (OpenAI, Cohere, Voyage), ~0 per worker, per-token cost

    Default is local with all-MiniLM-L6-v2 (~80MB) for dev/test.
    Production deployments with multiple workers SHOULD switch to sidecar
    or remote to avoid memory bloat.
    """
    type: Literal["local", "sidecar", "remote"] = "local"

    # Local provider fields
    model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Sidecar provider fields
    sidecar_url: str | None = None        # e.g., "http://localhost:8080"

    # Remote provider fields
    api_url: str | None = None            # e.g., "https://api.openai.com/v1/embeddings"
    api_key_env: str | None = None        # env var name, never raw key
    remote_model: str | None = None       # e.g., "text-embedding-3-small"


# Legacy alias for backwards compatibility
EncoderConfig = EmbeddingProviderConfig


class TenantPolicyConfig(BaseModel):
    allowed_providers: list[str] | None = None
    denied_models: list[str] = Field(default_factory=list)
    region: str | None = None
    compliance_class: Literal["regulated", "general"] = "general"
    failure_mode: Literal["fail_open", "fail_closed"] = "fail_open"
    max_cost_per_request: float | None = None

    # Three-level budget enforcement. "log" is too soft for prepaid or
    # regulated tenants — they need the request to actually be blocked.
    budget_enforcement: Literal["soft", "hard", "admission"] = "soft"
    # soft       — log drift when actual cost > estimate, do not block
    # hard       — terminate the request if provider-reported usage exceeds
    #              the limit (post-call check; the call has already happened
    #              but the response is rejected and the cost is logged as a
    #              budget overrun event for the tenant)
    # admission  — reject the request BEFORE the call if the routing-time
    #              estimate (including safety margin) exceeds the limit.
    #              Most conservative; cheapest in terms of wasted API spend.
    #
    # IMPORTANT: admission is an ESTIMATE-BASED GATE, not a distributed
    # semaphore. 10 concurrent requests can each pass admission individually
    # because each one independently sees "$0.50 remaining, my estimate is
    # $0.10, allowed" — and then 10 calls go through and the tenant overshoots
    # by $0.50. The router does NOT serialize concurrent requests against the
    # budget ledger; doing so would require a distributed lock and add ~5-15ms
    # to every call. For tenants that need strict spend limits, combine
    # admission (best-effort pre-call rejection) with hard (post-call
    # reconciliation) so concurrent overshoots are caught and rejected before
    # the response is returned to the caller. Hard mode is the only mode that
    # guarantees the spend limit is never exceeded — at the cost of paying
    # for some inference calls whose responses are then discarded.
    #
    # Recommended combinations:
    #   - "soft"             — dev, testing, internal tools
    #   - "admission"        — most production tenants (cheap, mostly correct)
    #   - "admission" + "hard" via post-call hook — prepaid/regulated tenants


class PolicyConfig(BaseModel):
    default_failure_mode: Literal["fail_open", "fail_closed"] = "fail_open"
    tenants: dict[str, TenantPolicyConfig] = Field(default_factory=dict)


class CacheConfig(BaseModel):
    enabled: bool = False
    soft_ttl_seconds: int = 3600          # cached responses still served within this window
    hard_ttl_seconds: int = 86400         # cached responses evicted entirely after this
    similarity_threshold: float = 0.95
    max_entries: int = 10000
    scope_by_tenant: bool = True
    scope_by_policy_version: bool = True
    invalidation_on_model_version_change: Literal["soft", "hard", "none"] = "soft"
    # soft = mark stale, allow serving with explicit opt-in
    # hard = evict immediately
    # none = ignore (caller's responsibility)
    default_max_age_seconds: int | None = None  # default freshness requirement; None = no default


class TokenAccountingConfig(BaseModel):
    routing_encoder: str = "cl100k_base"          # used by local tiktoken estimator
    reasoning_headroom_ratio: float = 0.15
    max_output_reservation: int = 4096
    context_safety_margin: float = 0.90           # capability filter rejects > 90% of window
    log_estimate_drift: bool = True               # log when estimate vs final differs > 15%


class CircuitBreakerConfig(BaseModel):
    failure_threshold: int = 5
    recovery_timeout: int = 30


class RateLimitConfig(BaseModel):
    rpm: int | None = None
    tpm: int | None = None


class ProviderConfig(BaseModel):
    api_key_env: str | None = None
    base_url: str | None = None
    region: str | None = None
    supports_prompt_caching: bool = False
    rate_limits: RateLimitConfig = Field(default_factory=RateLimitConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class ToolCapability(BaseModel):
    """
    Structured tool support. Treating supports_tools as a boolean misses
    real differences between providers:
      - Anthropic: native `tools` field, parallel tool calls
      - OpenAI: `tools` (preferred) or deprecated `functions`, parallel tool calls
      - Ollama: tool definitions injected into the system prompt (manual)
      - Some smaller models: single tool calls only, no streaming
    """
    format: Literal["none", "anthropic_tools", "openai_tools", "openai_functions",
                    "prompt_injected"] = "none"
    parallel_tool_calls: bool = False
    streaming_tool_calls: bool = False
    max_tools_per_request: int | None = None  # None = no known limit


class ModelConfig(BaseModel):
    provider: str
    context_window: int
    supports_vision: bool = False
    tool_capability: ToolCapability = Field(default_factory=ToolCapability)  # structured, see 9.4
    supports_structured_output: bool = False
    supports_prompt_caching: bool = False
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    cost_per_1k_cached_input: float = 0.0
    model_family: str = ""
    contract_class: str = "tier_3"
    tokenizer: str                        # required — refused at startup if unset
    # Examples: "cl100k_base", "o200k_base", "claude", "llama3", "deepseek"


class IntentConfig(BaseModel):
    utterances: list[str] = Field(default_factory=list)
    strong: str | None = None
    weak: str
    router: Literal["mf", "bert", "sw_ranking", "causal_llm"] | None = "mf"
    threshold: float = 0.10
    fallback_strong: str | None = None
    fallback_weak: str | None = None


class AvailabilityConfig(BaseModel):
    breaker_store: Literal["in_memory", "redis", "hybrid"] = "in_memory"
    rate_monitor_store: Literal["in_memory", "redis", "hybrid"] = "in_memory"
    redis_url: str | None = None
    # hybrid mode tuning
    hybrid_flush_interval_ms: int = 100   # how often to push local state to Redis
    hybrid_flush_event_threshold: int = 50  # or after this many events


class DegradationLevelConfig(BaseModel):
    name: str
    preserves_contract: bool = False


class DegradationConfig(BaseModel):
    levels: list[DegradationLevelConfig] = [
        DegradationLevelConfig(name="same_model_alt_deployment", preserves_contract=True),
        DegradationLevelConfig(name="same_family_same_contract", preserves_contract=True),
        DegradationLevelConfig(name="same_intent_rescore", preserves_contract=False),
        DegradationLevelConfig(name="emergency_fallback", preserves_contract=False),
        DegradationLevelConfig(name="fail", preserves_contract=False),
    ]


class ShadowConfig(BaseModel):
    enabled: bool = False
    sample_rate: float = 0.05
    shadow_model: str = "openai/gpt-4o"


class RetryConfig(BaseModel):
    max_attempts: int = 3
    backoff_base: float = 1.0
    backoff_multiplier: float = 2.0
    retryable_status_codes: list[int] = Field(default_factory=lambda: [429, 500, 502, 503, 504])
    # Streaming requests are idempotent-only by default. A partial stream
    # cannot be safely retried — the original model emitted half a response,
    # the retry would produce a duplicate prefix. Set to True ONLY when the
    # caller has confirmed their workload is OK with possible duplicate output.
    retry_partial_streams: bool = False


class TimeoutConfig(BaseModel):
    """
    Two-layer timeout model. The previous single-timeout model was ambiguous:
    "120s read timeout" could mean either "the whole request must finish in
    120s" or "each individual attempt has 120s". The blueprint now defines
    both explicitly.
    """
    # Per-attempt timeouts — apply to each individual provider call.
    connect_timeout: float = 5.0          # connection establishment
    attempt_read_timeout: float = 60.0    # one attempt's response read
    attempt_stream_timeout: float = 180.0 # one attempt's full stream duration

    # Global timeouts — apply to the entire request, including retries
    # and degradation ladder traversal. The router gives up when these
    # are exceeded, regardless of how many attempts remain.
    global_request_timeout: float = 120.0
    global_stream_timeout: float = 300.0


class MiddlewareConfig(BaseModel):
    retry: RetryConfig = Field(default_factory=RetryConfig)
    timeout: TimeoutConfig = Field(default_factory=TimeoutConfig)


class RouterConfig(BaseModel):
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    policies: PolicyConfig = Field(default_factory=PolicyConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    token_accounting: TokenAccountingConfig = Field(default_factory=TokenAccountingConfig)
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    intents: dict[str, IntentConfig]
    availability: AvailabilityConfig = Field(default_factory=AvailabilityConfig)
    degradation: DegradationConfig = Field(default_factory=DegradationConfig)
    shadow: ShadowConfig = Field(default_factory=ShadowConfig)
    middleware: MiddlewareConfig = Field(default_factory=MiddlewareConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "RouterConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))
```

---

## 8. Core Types

```python
# types.py

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenEstimate:
    """
    Routing-time token count for a SINGLE tokenizer family.

    NOT ground truth — different models use different tokenizers
    (cl100k_base for older OpenAI, o200k_base for GPT-4o, the Anthropic
    tokenizer for Claude, the Llama tokenizer for Llama models).

    The router computes a TokenEstimate for every configured family
    in Phase A.1 (concurrently with the encoder) and stores them in a
    MultiFamilyTokenMap. Phase B picks the right one in O(1) based on
    the intent pair's strong-model tokenizer.

    The definitive count comes from the provider's response usage block
    after the call completes (FinalTokenCount / Usage).
    """
    estimated_input_tokens: int
    estimated_output_tokens: int          # caller-specified or default
    reasoning_headroom_tokens: int
    estimated_total_context: int
    encoder_used: str                     # "cl100k_base" | "o200k_base" | "claude" | ...
    is_estimate: bool = True              # always True; flag exists for type clarity


@dataclass(frozen=True)
class MultiFamilyTokenMap:
    """
    Token counts for every configured tokenizer family, computed
    concurrently in Phase A.1. Phase B looks up the count for the
    chosen pair's tokenizer family in O(1).
    """
    counts: dict[str, TokenEstimate]      # keyed by tokenizer name
    families_computed: tuple[str, ...]    # tuple of all families included

    def for_family(self, tokenizer: str) -> TokenEstimate:
        """O(1) lookup. Raises KeyError if the family was not pre-computed."""
        return self.counts[tokenizer]

    def for_model(self, model: ModelConfig) -> TokenEstimate:
        """Convenience: look up by model, using its declared tokenizer."""
        return self.counts[model.tokenizer]


@dataclass(frozen=True)
class FinalTokenCount:
    """
    Definitive token count from the provider's response. Populated after
    the LLM call returns. Used for billing and Usage computation. Never
    used for routing decisions because by then the routing has happened.
    """
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int              # provider-reported cache hits
    source: str                           # "openai_response" | "anthropic_response" | ...


@dataclass(frozen=True)
class Usage:
    """
    Definitive usage from the provider's response. The router never
    estimates these — they come from the LLM response payload. This is
    the only number used for cost attribution and billing.
    """
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int              # provider-native cached tokens
    estimated_cost_usd: float
    source: str                           # "openai_response" | "anthropic_response" | ...


@dataclass(frozen=True)
class RoutingLatency:
    """
    Latency breakdown. Phase A.1 and A.2 are concurrent groups, so each
    group's wall-clock time is the max() of its components, not the sum.
    """
    # Phase A.1 — fully concurrent (no shared deps)
    policy_eval_ms: float
    encoder_pass_ms: float                # shared singleton, fires once
    multi_family_token_count_ms: float    # all configured tokenizer families,
                                          # computed concurrently with encoder
    phase_a_1_wall_clock_ms: float        # max() of the three above

    # Phase A.2 — concurrent, gated on encoder completion
    cache_lookup_ms: float
    intent_classification_ms: float
    phase_a_2_wall_clock_ms: float        # max() of the two above

    # Phase B — sequential (token estimate is now an O(1) lookup, not a recompute)
    capability_filter_ms: float
    difficulty_scoring_ms: float
    availability_check_ms: float
    provider_adaptation_ms: float

    total_routing_ms: float               # phase_a_1 + phase_a_2 + phase_b sum


@dataclass(frozen=True)
class RoutingProvenance:
    """Audit-grade provenance for every routing decision."""
    policy_version: str
    route_reason_codes: list[str]         # ["intent_match", "difficulty_below_threshold", "weak_selected"]
    expansion_step: int                   # 0 = pair selected directly, 1-5 = expansion path
    expansion_reason: str | None          # "strong_over_budget" | "weak_no_vision" | ...
    degradation_level: int                # 0 = primary, 1-5 = ladder
    fallback_depth: int                   # how many fallbacks attempted
    cache_source: str | None              # "semantic" | "provider_native" | None
    routing_encoder: str                  # tokenizer family used for the selected model
    encoder_invocation_count: int         # ADR-003 invariant: must be 1; >1 is a regression
    provider_request_id: str | None       # provider's correlation ID
    session_id: str | None                # recorded, not used for routing (yet)
    tenant_id: str | None
    failure_mode: str                     # "fail_open" | "fail_closed"
    # Streaming resume audit fields
    is_stitched: bool                     # True if response was reconstructed via stateful_resume
    stitch_count: int                     # number of resume attempts (0 if not stitched)


@dataclass(frozen=True)
class RoutingDecision:
    intent: str
    intent_confidence: float
    difficulty_score: float | None
    threshold: float | None
    selected_model: str
    original_model: str | None
    cache_hit: bool
    cache_source: str | None
    fallback_applied: bool
    degradation_level: int
    filtered_models: list[str]
    reason: str
    latency: RoutingLatency
    provenance: RoutingProvenance
    token_map: MultiFamilyTokenMap        # all configured families, computed in A.1
    selected_family_estimate: TokenEstimate  # the one used by the selected model
    final_token_count: FinalTokenCount | None  # populated after LLM call


@dataclass(frozen=True)
class CompletionResult:
    content: str
    model: str
    routing: RoutingDecision
    usage: Usage
    provider: str
    provenance: RoutingProvenance
    raw_response: Any


@dataclass(frozen=True)
class StreamChunk:
    delta: str
    model: str
    done: bool
    routing: RoutingDecision | None
    usage: Usage | None
```

---

## 9. Component Specifications

### 9.1 Policy Engine (Stage 0)

**Responsibility:** Evaluate routing constraints before any routing logic runs.

```python
@dataclass(frozen=True)
class PolicyDecision:
    eligible_providers: list[str]
    eligible_regions: list[str]
    max_budget_usd: float
    compliance_class: str
    failure_mode: str                     # "fail_open" | "fail_closed"
    denied: bool
    deny_reason: str | None
```

**Key rules:**
- Runs before cache. A cached response from a different tenant must not be served.
- When no `tenant_id` is provided, the `general` tenant policy applies.
- `failure_mode` propagates to the degradation ladder. `fail_closed` stops at contract boundary.
- Budget enforcement is per-request only. Per-session budget tracking is deferred until session behavior is understood from traffic data.

---

### 9.2 Semantic Cache (Stage 1)

Same mechanism as v1, with scoped cache keys and freshness handling:

**Cache key scoping (prevents cross-tenant leakage AND contract mismatch):**

The cache key is **not** just the embedding plus tenant. Two semantically identical queries can have completely different request contracts — one might require JSON output, another might require a specific tool schema, another might use a different system prompt — and serving a tool-less response to a tool-requesting caller is a runtime crash, not a quality regression.

The cache key includes a **request-contract fingerprint** alongside the scope:

```python
@dataclass(frozen=True)
class RequestContractFingerprint:
    """
    Hash of all request fields that can change the SHAPE of a valid response.
    Two requests with the same embedding but different fingerprints MUST get
    different cache entries. Otherwise the router serves contractually invalid
    responses to callers who have no way to detect the mismatch.

    System prompt handling: hashing the rendered system prompt directly
    kills cache hit rates for any application that injects dynamic context
    (current time, request ID, user name, session ID, etc.). Instead, the
    caller can supply a system_prompt_template_id and the router fingerprints
    that — plus a hash of the *static* parameters that affect the contract,
    not the volatile ones. If no template_id is provided, the router falls
    back to hashing the rendered string (safe but lower hit rate).
    """
    system_prompt_template_id: str | None # caller-supplied stable ID
    system_prompt_static_params_hash: str # sha256 of {key: value} for params
                                          # the caller declared as cache-relevant
    system_prompt_rendered_hash: str | None  # fallback: sha256 of rendered prompt
                                              # (used when template_id is None)
    tool_definitions_hash: str            # sha256 of canonicalized tool schema
    json_schema_hash: str                 # sha256 of structured output schema
    contract_class: str                   # tier_1 | tier_2 | tier_3
    needs_streaming: bool
    required_tool_format: str             # "anthropic_tools" | ... | "none"

@dataclass(frozen=True)
class CacheScope:
    tenant_id: str | None
    policy_version: str
    model_override: str | None
    contract: RequestContractFingerprint  # required, never optional
```

The fingerprint is computed once per request, in Phase A.1, and is part of every cache lookup and put. A cached response is returned only when ALL of: tenant matches, policy version matches, model override matches, AND every field of the contract fingerprint matches.

This rules out an entire class of correctness bugs that semantic-only caches inevitably hit:
- A "summarize this" query without tools cannot serve a cached "summarize this" response that included a `web_search` tool call.
- A streaming JSON request cannot serve a cached non-streaming markdown response.
- A request with a custom system prompt cannot serve a cached response generated under the default system prompt.

Cache keys are now narrower but correct. The hit rate is lower than a naive semantic cache would report; the hits that DO occur are safe to serve.

**Cache hit telemetry reconstruction:**

When Stage 1 returns a hit, the router cancels the in-flight intent classification (Stage 2 in Phase A.2). This saves the encoder cost on the next request and removes the need to run the difficulty scorer entirely. But it also means the live request never produces a fresh `intent`, `intent_confidence`, or `difficulty_score` — and without those fields, every cache hit becomes a hole in the analytics pipeline.

The fix: when a response is **put** into the cache, the routing metadata (intent name, intent confidence, difficulty score, selected model) is stored as part of the `CacheEntry`. When the entry is later **served** on a hit, the router reconstructs a `RoutingDecision` using the cached metadata and marks the provenance with `cache_source: "semantic"` and `route_reason_codes: ["cache_hit", "telemetry_reconstructed"]`.

Downstream telemetry consumers see a fully-populated `RoutingDecision` for every request, hits and misses alike. The provenance flag makes it possible to filter cache-hit decisions out of accuracy metrics (the cached intent classification reflects the original request, not necessarily the current one — semantic similarity ≠ intent identity in the general case).

**Two-level TTL:**
- `soft_ttl_seconds` (default 1h) — within this window, the entry is served if the request has no stricter freshness requirement.
- `hard_ttl_seconds` (default 24h) — past this point, the entry is evicted entirely. No request can serve it.
- Soft and hard TTLs exist because semantic caches are fuzzy. A cached "explain quicksort" response is fine for hours; a cached "BTC price" response is wrong after seconds. Per-request freshness control is the only honest answer.

**Per-request freshness requirements:**

Callers can pass `max_age_seconds` in the requirements dict to override the default soft TTL:

```python
result = await router.acomplete(
    messages=[{"role": "user", "content": "What's the BTC price right now?"}],
    requirements={"max_age_seconds": 0},  # bypass cache entirely
)

result = await router.acomplete(
    messages=[{"role": "user", "content": "Explain quicksort"}],
    requirements={"max_age_seconds": 7200},  # 2-hour staleness OK
)
```

A cache entry is served only if `entry.age_seconds <= request.max_age_seconds`. If the entry is older than `max_age_seconds` but younger than `hard_ttl_seconds`, the request misses cache (the entry stays for other requests with looser freshness needs).

**Model version invalidation is configurable, not automatic:**
- `soft` (default) — when a model version changes, mark affected entries as stale. They are still served if the caller explicitly opts in via `requirements={"allow_stale_model_version": True}`. Most cached responses remain valid across minor model updates, and total invalidation wastes money.
- `hard` — evict affected entries immediately. Use when you need strict response provenance (regulated workloads).
- `none` — ignore model version changes entirely. Caller is responsible for cache hygiene.

**Top-K metadata leak — why pre-filtering is mandatory:**

A naive vector store implementation does post-filtering: search the index for the K nearest neighbors, then drop the ones whose metadata doesn't match. This is **incorrect** for a multi-tenant cache and the library forbids it.

Concrete failure: tenant `acme` queries "explain quicksort". The vector store's 5 nearest neighbors are all responses to the same query, but they belong to tenants `globex`, `initech`, `umbrella`, `wayne`, and `stark`. Post-filtering drops all five and returns no hit, even though `acme` has a perfect match for the same query at position #6 in the index. Tenant A's traffic starves tenant B's cache.

The `CacheStore` protocol requires that scope constraints are applied **inside the index query**, not after:

```python
class CacheStore(Protocol):
    """
    Implementations MUST apply scope constraints (tenant_id, policy_version,
    model_override) as PRE-FILTERS within the vector index query, not as
    post-filters on returned results. Post-filtering is incorrect for
    multi-tenant deployments and will cause cache starvation.

    Concretely:
      - pgvector: use a WHERE clause inside the SQL query, not on results
      - Pinecone: use the `filter` parameter in the query() call
      - Qdrant: use the `query_filter` parameter
      - Weaviate: use `where` inside the GraphQL query
      - In-memory default: filter the candidate set BEFORE computing similarity
    """

    async def get(
        self,
        embedding: list[float],
        threshold: float,
        scope: CacheScope,
        max_age_seconds: int | None,
    ) -> CacheEntry | None:
        """
        MUST apply scope as a pre-filter. Implementations that post-filter
        violate the contract and will be rejected by the conformance tests.
        """
        ...

    async def put(
        self,
        embedding: list[float],
        result: CompletionResult,
        soft_ttl: int,
        hard_ttl: int,
        scope: CacheScope,
    ) -> None: ...

    async def evict_expired(self) -> int: ...
    async def mark_stale_by_model(self, model: str) -> int: ...
    async def evict_by_model(self, model: str) -> int: ...

# CacheScope and RequestContractFingerprint are defined above.

@dataclass(frozen=True)
class CacheEntry:
    result: CompletionResult
    created_at: float
    age_seconds: float
    is_stale_model_version: bool
    cached_intent: str                    # for telemetry reconstruction on hit
    cached_intent_confidence: float       # for telemetry reconstruction on hit
    cached_difficulty_score: float | None # for telemetry reconstruction on hit
    cached_selected_model: str            # the model that produced this entry
```

The conformance test suite includes a multi-tenant cache test that fails any implementation doing post-filtering: it inserts 100 entries for tenant `globex` and 1 entry for tenant `acme`, then queries from `acme`. A correct implementation returns the `acme` entry; a post-filtering implementation returns nothing.

**Conformance test bundle as part of the protocol contract:**

The library ships `tests/cache_conformance.py` as a public test module. Any third-party `CacheStore` implementation (Redis, Postgres+pgvector, Chroma, Qdrant, Weaviate, in-house) MUST run this suite against its implementation and pass every test before the implementation is considered valid. The conformance test is not a suggestion — it is part of the protocol contract, on the same footing as the type signatures.

The bundle includes:

1. **Multi-Tenant Starvation Test.** Insert 100 semantically-similar entries for tenant A. Insert 1 entry for tenant B with the SAME embedding. Query from tenant B. A passing implementation returns B's entry. A failing implementation (post-filtering) returns nothing because the K-NN result was crowded out.

2. **Contract Fingerprint Isolation Test.** Insert one entry with `needs_streaming=True`. Insert another with the same embedding and `needs_streaming=False`. Query with each contract. A passing implementation returns each entry under its own contract; never serves the streaming entry to a non-streaming query or vice versa.

3. **Policy Version Invalidation Test.** Insert an entry under `policy_version=v1`. Bump `policy_version` to `v2`. Query with `v2`. A passing implementation does NOT return the `v1` entry.

4. **Soft / Hard TTL Test.** Insert an entry with `soft_ttl=1s`, `hard_ttl=10s`. Wait 2s. Query with `max_age_seconds=10` — must hit (entry is past soft TTL but caller allows it). Wait 9s more. Query with any `max_age_seconds` — must miss (entry is past hard TTL).

5. **Freshness Override Test.** Insert an entry with `soft_ttl=3600s`. Query with `max_age_seconds=0` — must miss (caller demands zero staleness).

6. **Model Version Invalidation Test (soft mode).** Insert entries with `model="claude-sonnet-4-20250514"`. Trigger `mark_stale_by_model("claude-sonnet-4-20250514")`. Query without opting into stale entries — must miss. Query with `allow_stale_model_version=True` — must hit. Trigger `evict_by_model(...)`. Both queries must miss.

7. **Concurrent Insert Test.** From 10 concurrent tasks, insert 10 entries with distinct embeddings under the same tenant. Verify no entries are lost and no entries are corrupted.

A new `CacheStore` implementation lives in `tests/cache_conformance.py::run_conformance(store)` and is exercised against `InMemoryCacheStore`, `RedisCacheStore`, and any vendor implementations the library ships. Third parties wiring up a custom backend run the same function against their store as part of their CI.

The bundle is documented in the `CacheStore` protocol docstring with the path to the conformance runner, so implementers cannot miss it.

---

### 9.3 Token Accounting

The router has **two distinct token measurements** with very different purposes. Conflating them is a common mistake that produces either incorrect routing (when an estimate is treated as ground truth) or doubled latency (when a counting API is called before inference).

**Routing-time estimates (`MultiFamilyTokenMap`):**

In Phase A.1, the router computes a `TokenEstimate` for **every configured tokenizer family** concurrently with the encoder pass. The result is a `MultiFamilyTokenMap` — a dict keyed by tokenizer name. Phase B does not re-tokenize; it looks up the count for the chosen pair's tokenizer family in O(1).

**Why all families up front?** Tokenizers are cheap (~1ms each on a typical chat message). The previous design computed a single "coarse" estimate in A.1 and then re-tokenized in Phase B once intent classification picked a pair. That re-tokenization added ~10ms to the sequential phase for no good reason — we knew at config time which tokenizer families were possible, so we could have computed all of them up front.

```python
# Configured families come from the model catalog at startup.
# Example: {"cl100k_base", "o200k_base", "claude", "llama3", "deepseek"}

# Phase A.1 dispatches all of them concurrently to the CPU executor:
async def compute_all_families(text: str, families: set[str]) -> MultiFamilyTokenMap:
    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(cpu_executor, count_tokens, text, family)
        for family in families
    ]
    counts = await asyncio.gather(*tasks)
    return MultiFamilyTokenMap(
        counts={family: estimate for family, estimate in zip(families, counts)},
        families_computed=tuple(families),
    )
```

For 4 configured families on a typical message, the wall-clock cost is bounded by the slowest tokenizer (~2ms) because they all run in parallel on the thread pool. The CPU cost is ~8ms total, but that CPU time is spent off the event loop and does not block other requests.

Tokenizer drift is now a non-issue: each model gets the count from its own tokenizer family, with no normalized-encoder approximation. The capability filter's safety margin can be tighter than the previous design allowed.

**Tokenizer registry:**

```python
class TokenizerRegistry:
    """Maps tokenizer names to tokenizer instances. Loaded once at startup."""

    def __init__(self, model_catalog: dict[str, ModelConfig]) -> None:
        # Discover unique tokenizers from the model catalog.
        self._families = {model.tokenizer for model in model_catalog.values()}
        self._tokenizers = {family: load_tokenizer(family) for family in self._families}

    def families(self) -> set[str]:
        return self._families

    def for_family(self, family: str) -> Tokenizer:
        return self._tokenizers[family]
```

The registry is built from the model catalog at router initialization. Each `ModelConfig` declares its `tokenizer` field (e.g., `o200k_base`, `claude`, `llama3`). The router refuses to start if a configured model has no known tokenizer — silent fallback to a wrong tokenizer is exactly the failure mode this whole system is trying to avoid.

**Why not call the provider's counting API?** OpenAI and Anthropic do not offer a token counting endpoint that is faster than a local tokenizer. Calling an API just to count tokens before calling the LLM API doubles your latency for no benefit. The router never does this.

**Definitive count (`FinalTokenCount` and `Usage`):**

Comes from the provider's response payload after the LLM call completes. Used for cost attribution, billing, telemetry, and the per-tenant budget ledger. This is the only number that ever appears in invoices or accounting. Includes provider-native cache hits (`cached_input_tokens`), which routing-time estimates cannot know about.

**Capability filter integration:**

The capability filter calls `token_map.for_model(candidate)` for each candidate model and uses the resulting estimate against `candidate.context_window`, with a configurable safety margin (default: routing rejects models where the estimate exceeds 90% of the window). Because each candidate gets its own family-correct count, the safety margin protects only against minor drift (special tokens, system prompt overhead) rather than the 25% gulf between `cl100k_base` and `o200k_base`.

**Cost forecasting against the budget** uses `token_map.for_model(candidate) × candidate.cost_per_1k_input` for the routing decision, then reconciles against `Usage.estimated_cost_usd` post-call. If the post-call cost exceeds the budget by more than the safety margin, the discrepancy is logged for telemetry and (depending on tenant `budget_enforcement` mode) may trigger hard rejection of the response.

---

### 9.4 Capability Filter

The capability filter eliminates models that physically cannot handle the request. It runs in Phase B, after the refined token estimate is available and the policy decision is in hand.

**Tool capability is structured, not boolean.** Different providers have meaningfully different tool implementations, and treating them all the same is a recipe for runtime errors:

- **Anthropic**: native `tools` field, parallel tool calls, streaming tool calls.
- **OpenAI**: `tools` (preferred) or deprecated `functions`, parallel tool calls, streaming tool calls.
- **Ollama**: tool definitions injected into the system prompt — works for some models, fails silently for others, no parallel calls, no streaming.
- **Smaller models**: may support single tool calls but not parallel ones, or may have a hard limit on the number of tools per request.

The request declares a `ToolRequirement`:

```python
@dataclass(frozen=True)
class ToolRequirement:
    needs_tools: bool
    needs_parallel_calls: bool = False
    needs_streaming_tool_calls: bool = False
    tool_count: int = 0
    acceptable_formats: set[str] = field(default_factory=lambda: {
        "anthropic_tools", "openai_tools"
    })
    # prompt_injected is opt-in because it's not reliable across all models
```

The filter matches each candidate against the requirement:

```python
CONTEXT_SAFETY_MARGIN = 0.90  # leave 10% headroom for special tokens, system overhead

def matches_tool_requirement(model: ModelConfig, req: ToolRequirement) -> bool:
    if not req.needs_tools:
        return True
    cap = model.tool_capability
    if cap.format == "none":
        return False
    if cap.format not in req.acceptable_formats:
        return False
    if req.needs_parallel_calls and not cap.parallel_tool_calls:
        return False
    if req.needs_streaming_tool_calls and not cap.streaming_tool_calls:
        return False
    if cap.max_tools_per_request is not None and req.tool_count > cap.max_tools_per_request:
        return False
    return True

eligible = [
    model for model in candidate_models
    if (not needs_vision or model.supports_vision)
    and matches_tool_requirement(model, tool_req)
    and (not needs_structured_output or model.supports_structured_output)
    and (token_map.for_model(model).estimated_total_context
         <= model.context_window * CONTEXT_SAFETY_MARGIN)
    and (model.provider in policy.eligible_providers)
    and (model.name not in tenant_policy.denied_models)
    and (estimated_cost(model, token_map.for_model(model)) <= policy.max_budget_usd)
]
```

A request that asks for parallel tool calls against an Ollama model with `format: "prompt_injected"` is filtered out, even if `tools` is loosely supported. Better to fall back to a more capable model than to discover the limitation at runtime.

---

### 9.5 Intent Classifier (Stage 2)

Same as v1. No changes.

---

### 9.5b Candidate Set Expansion (When the Intent Pair Is Eliminated)

The capability filter can leave the intent's `(strong, weak)` pair empty — the strong model exceeds the budget, the weak model doesn't support the required tool format, vision is required and neither model supports it, etc. The previous spec only handled provider unavailability via the degradation ladder; it did not say what happens when the pair is filtered out *before* the LLM call is even attempted.

**Expansion rule:** if filtering eliminates both members of the selected intent's pair, the router walks an expansion sequence to find the nearest eligible alternative:

```
Step 1: Same intent's fallback pair
        Use intent.fallback_strong / intent.fallback_weak. Re-filter.
        If at least one survives → use it (re-score difficulty if both survive).

Step 2: Same model_family across all intents
        Find any model in the catalog with the same model_family as the
        eliminated strong model AND a contract_class >= the requirement.
        Re-filter against the request constraints.

Step 3: Default intent's pair
        Use the default intent's (strong, weak) pair. Re-filter.

Step 4: Default intent's fallback pair
        Use default.fallback_strong / default.fallback_weak. Re-filter.

Step 5: Any model that satisfies the capability filter
        Last-resort: any model in the catalog that passes the filter,
        sorted by cost ascending. Difficulty scoring is skipped.

Step 6: Fail
        Raise NoEligibleModelError with the reason chain attached.
```

**Difference from the degradation ladder:** the degradation ladder runs in Stage 4 *after* a model has been selected, and handles runtime failures (provider down, rate limit hit, request timeout). Expansion runs in Stage 2/3 *before* the LLM call, when the selected pair is structurally invalid for the request.

The two systems share a vocabulary (`expansion_step` and `degradation_level` both go into the provenance) but they fire at different points and handle different failure modes. A request can use both: expansion finds an alternative pair, then that alternative gets degraded by the ladder when its provider goes down mid-flight.

**fail_closed interaction:** if the request's policy is `fail_closed` and the original pair is eliminated, expansion is restricted to steps 1-2 (same fallback pair, same family). Steps 3-5 cross intent or contract boundaries and may produce a response that does not match the contract the caller asked for. fail_closed tenants get an explicit error rather than a silent contract change.

---

### 9.6 Difficulty Scorer (Stage 3)

Same as v1. No changes.

---

### 9.7 Availability Guard + Degradation Ladder (Stage 4)

**Circuit breaker:** State machine same as v1 (closed → open → half-open → closed). Failures that trigger: connection timeouts, HTTP 500/502/503/504. HTTP 429 is handled by the rate monitor, not the breaker.

**Distributed state (the multi-worker problem):**

A naive in-process breaker is wrong for any deployment with more than one process. If one Uvicorn worker trips its breaker because OpenAI is down, the other 7 workers keep hammering the dead endpoint until they each fail independently. That is a thundering herd, and it makes the breaker counterproductive.

The library exposes a `BreakerStateStore` protocol with two implementations:

```python
class BreakerStateStore(Protocol):
    async def get_state(self, provider: str) -> BreakerState: ...
    async def record_failure(self, provider: str) -> int: ...        # returns new failure count
    async def record_success(self, provider: str) -> None: ...
    async def trip(self, provider: str, recovery_at: float) -> None: ...
    async def try_half_open(self, provider: str) -> bool: ...        # atomic CAS

@dataclass
class BreakerState:
    status: Literal["closed", "open", "half_open"]
    failure_count: int
    opened_at: float | None
    recovery_at: float | None
```

- **`InMemoryBreakerStore`** (default) — single-process state. Acceptable for single-worker deployments, local development, and CLI tools.
- **`RedisBreakerStore`** (optional) — uses `INCR` for atomic failure counters and `SET NX EX` for atomic state transitions. All workers in the fleet observe the same breaker state.
- **`HybridBreakerStore`** (recommended for production) — combines local in-memory state with asynchronous Redis sync. The hot path (checking whether the breaker is open) reads from local memory at O(1) — no network round-trip. State changes are written through to Redis in the background and propagated to other workers via Redis Pub/Sub. The local copy is updated when Pub/Sub messages arrive.

**Why hybrid is the production default:**

A pure Redis breaker adds 2-10ms of network round-trip on **every** routing decision. That overhead is paid by every request, healthy or not, which defeats the point of optimizing Phase B latency. The hybrid model pays the network cost only on state transitions (rare), not on state checks (every request).

```python
class HybridBreakerStore(BreakerStateStore):
    """
    Local read, async-write, Pub/Sub propagation.

    Hot path (every request): O(1) local dict lookup.
    State change (rare): atomic Redis SET NX EX + Pub/Sub publish.
    Other workers: subscribe to the channel and update local state.
    """

    def __init__(self, redis_url: str):
        self._local: dict[str, BreakerState] = {}
        self._redis = redis.from_url(redis_url)
        self._pubsub_task: asyncio.Task | None = None

    async def get_state(self, provider: str) -> BreakerState:
        # Hot path — no I/O.
        return self._local.get(provider, BreakerState(status="closed", ...))

    async def trip(self, provider: str, recovery_at: float) -> bool:
        # Single-winner CAS in Redis (same as RedisBreakerStore).
        won = await self._redis.set(
            f"breaker:{provider}:tripped",
            str(recovery_at),
            nx=True,
            ex=5,
        )
        if won:
            new_state = BreakerState(status="open", opened_at=time.time(), recovery_at=recovery_at)
            self._local[provider] = new_state
            # Notify other workers — they update their local copy on receipt.
            await self._redis.publish(
                f"breaker:events",
                json.dumps({"provider": provider, "state": "open", "recovery_at": recovery_at}),
            )
        return bool(won)

    async def _pubsub_loop(self) -> None:
        """Background task: listens for state changes from other workers."""
        pubsub = self._redis.pubsub()
        await pubsub.subscribe("breaker:events")
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            event = json.loads(message["data"])
            self._local[event["provider"]] = BreakerState(
                status=event["state"],
                recovery_at=event.get("recovery_at"),
                ...
            )
```

**Convergence guarantees:**

The hybrid model is eventually consistent. There is a brief window (typically <100ms) between a worker tripping the breaker and the other workers' local copies being updated via Pub/Sub. During that window, other workers may still hit the failing provider. This is acceptable for breakers because:

1. The window is short relative to typical recovery timeouts (30s+).
2. Each worker's local breaker also trips on its own failures, so the slow propagation doesn't prevent local protection.
3. Strict consistency would require synchronous Redis reads on every request, which costs more latency than it saves.

The same hybrid pattern applies to the rate monitor: local sliding-window counters with periodic flush to Redis (default: every 100ms or every 50 events, whichever comes first).

**The trip-time herd problem:**

If 10 workers detect a provider failure in the same millisecond, a naive implementation would have all 10 workers attempt to flip the breaker from CLOSED to OPEN simultaneously. Even if the flips are individually atomic, this can cause the breaker to flap (close → open → close → open) as workers race against each other and the recovery timer.

The fix is to make `trip()` idempotent via a single-winner CAS:

```python
async def trip(self, provider: str, recovery_at: float) -> bool:
    """
    Attempt to trip the breaker. Returns True if THIS worker won the
    race and actually flipped the state, False if another worker
    already tripped it within the cool-down window.

    Implementation: SET NX EX <cool_down_seconds> on a "tripped" sentinel
    key. Only the first worker to set the key wins and broadcasts the
    state change. The other 9 workers see "already tripped" and respect
    the existing OPEN state without trying to flip it again.

    The cool_down window prevents flap: even if a recovery probe fails
    and re-trips, the second trip uses the same single-winner mechanism.
    """
    key = f"breaker:{provider}:tripped"
    cool_down_seconds = 5
    won = await self._redis.set(key, str(recovery_at), nx=True, ex=cool_down_seconds)
    if won:
        await self._redis.hset(f"breaker:{provider}:state", mapping={
            "status": "open",
            "opened_at": time.time(),
            "recovery_at": recovery_at,
        })
        return True
    return False
```

The same single-winner pattern applies to the half-open probe: only one worker is allowed to make the probe call at a time. The probe key has a short TTL, so if the probing worker dies mid-probe, another worker can take over after the TTL expires.

The same protocol pattern applies to the rate monitor (`RateMonitorStore` with in-memory and Redis implementations). The Redis implementation uses sliding-window counters via `ZADD` + `ZREMRANGEBYSCORE`.

**Configuration:**

```yaml
availability:
  breaker_store: "in_memory"        # in_memory | redis
  rate_monitor_store: "in_memory"   # in_memory | redis
  redis_url: null                   # required if either is "redis"
```

**Rate monitor:** Same as v1. Tracks RPM/TPM in a sliding window. Proactively reroutes at 90% utilization.

**Degradation ladder (replaces blind fallback):**

```
Level 0: Primary target (no degradation)
Level 1: Same model, different deployment/region
Level 2: Same model family + same contract class
Level 3: Re-score against remaining eligible models
Level 4: Emergency fallback from intent config
Level 5: Fail — raise AllProvidersFailed
```

**Policy interaction:** `fail_closed` stops the ladder at the first level where `preserves_contract: false`. This means regulated tenants get Level 1-2 only; if those fail, the request is rejected rather than silently degraded to an incompatible model.

---

### 9.8 Provider Adapters

```python
class ProviderAdapter(Protocol):
    async def prepare_request(
        self,
        messages: list[dict],
        model: str,
        tools: list[dict] | None,
        token_estimate: TokenEstimate,
    ) -> ProviderRequest: ...

    async def normalize_response(
        self,
        raw_response: Any,
        routing: RoutingDecision,
    ) -> CompletionResult: ...

    async def normalize_stream(
        self,
        raw_stream: AsyncIterator,
        routing: RoutingDecision,
    ) -> AsyncIterator[StreamChunk]: ...

    def supports_native_cache(self) -> bool: ...
```

**AnthropicAdapter:** cache_control injection, tool schema translation, stop_reason mapping, cached token extraction.

**OpenAIAdapter:** long-prefix ordering for automatic caching, json_schema structured output, streaming usage inclusion.

**OllamaAdapter:** /api/chat format translation, limited tool support.

**Output contracts (`contracts/`):**
- `tool_schema.py` — Normalize tool definitions across providers.
- `json_contract.py` — Validate structured output against JSON schema. Retry on validation failure.
- `stream_contract.py` — Streaming failure handling, with two **explicit** modes:

**Streaming failure is hard. The library is honest about what it can and cannot do:**

```python
class StreamFailureMode(str, Enum):
    FAIL_FAST = "fail_fast"           # default — raise on stream break
    STATEFUL_RESUME = "stateful_resume"  # EXPERIMENTAL — see warnings below
```

> **EXPERIMENTAL FEATURE WARNING.** `stateful_resume` is marked experimental in v1. It works correctly in narrowly-scoped scenarios (Anthropic → Anthropic, same model family, plain text, safe boundary) and produces visible quality regressions outside them. The router enforces every safety condition listed below as a hard runtime check; if any check fails, the router transparently downgrades to `fail_fast`. Even within the supported envelope, the feature is subject to provider behavior changes that the library cannot detect. Production deployments should leave `fail_fast` as the default and only opt into `stateful_resume` after measuring quality on their specific workload.

- **`fail_fast` (default)** — If the stream disconnects, the router raises `StreamInterrupted` with the partial content the caller has already received. The caller decides whether to retry from scratch, show the partial response, or surface an error. This is the only mode that works across all providers and all contract classes.

- **`stateful_resume` (EXPERIMENTAL, opt-in, contract-restricted, boundary-safe, provider-restricted)** — The router buffers chunks as they stream and, on disconnect, attempts to continue from the fallback model by injecting the buffered content as a partial assistant message. This works only when **all** of the following hold:
  - **The originating provider supports native assistant prefill.** Anthropic supports this directly: a `messages` array can end with an assistant role and the model continues from there. Standard OpenAI Chat Completions does **not** support assistant prefill — sending an assistant message as the last entry causes the model to start a new response rather than continue the existing one. For OpenAI sources, `stateful_resume` is not available; the router transparently downgrades to `fail_fast`.
  - **Provider-family lock (HARD).** If a stream starts on Anthropic, it can ONLY resume on another Anthropic model. Cross-family resume (Anthropic → OpenAI, OpenAI → Anthropic) is forbidden even when both providers nominally accept assistant messages — the prefill semantics differ enough to produce visible "double start" or contract violations. The router enforces this with a runtime assertion against the originating model's `model_family` and the fallback's `model_family`. A mismatch unconditionally downgrades to `fail_fast` and is logged with reason code `cross_family`.
  - Both the failed model and the fallback model are in the same `contract_class` (same tool schema, same output format).
  - The session is not in a strict JSON mode (prefill breaks JSON schema validation).
  - **The buffered content ends at a safe boundary.** This is the most important constraint and the one most easily missed.
  - **Hallucination / completion-anxiety risk acknowledged.** Even when all the above conditions are met, prefill-based continuation can produce repetition (the model re-emits part of the buffered content) or premature summarization (the model treats the buffer as "almost done" and wraps up early). These are known failure modes that the router cannot prevent. The `is_stitched` provenance flag exists specifically so that downstream evaluators can identify and audit these responses.

  **Provider matrix (current as of v1):**

  | Source provider | Native assistant prefill | `stateful_resume` available |
  |---|---|---|
  | Anthropic | yes | yes (within Anthropic) |
  | OpenAI Chat Completions | no | no — downgrades to fail_fast |
  | OpenAI Responses API | partial (varies by model) | no — treated as no until reliable |
  | Ollama | model-dependent | no — too inconsistent |

  The matrix is encoded in the `ProviderAdapter` interface (`supports_assistant_prefill() -> bool`), not hardcoded in the stream contract. When new providers add native prefill support, they declare it through the adapter and the router picks it up automatically.

  **The token boundary problem:** LLMs tokenize text in chunks, not characters. If a stream breaks after the character string `"The capital of Fra"`, the original model emitted tokens for `"The"`, `" capital"`, `" of"`, and a *partial token* for `" Fra"`. Different tokenizers split that string differently, so when the buffered content is sent as prefill to the fallback model, the fallback tokenizes `" Fra"` differently — and either re-completes it as `" FraFrance is Paris"`, or rejects the prefill because it doesn't end on a valid token boundary, or silently produces garbage.

  **Safe boundary requirement:** `stateful_resume` only attempts continuation when the buffered content ends with one of:
    - a newline (`\n`)
    - a sentence terminator followed by whitespace (`. `, `! `, `? `)
    - a paragraph break (`\n\n`)
    - a code block delimiter (` ``` `)

  These boundaries are robust across tokenizers because almost every tokenizer treats them as token-ending characters. If the stream breaks mid-word or mid-token, the router truncates the buffer back to the last safe boundary before attempting resume. If no safe boundary exists in the buffer, the router falls back to `fail_fast` mode and surfaces the partial content to the caller.

  **Provenance:** when a response is produced via stateful resume, `RoutingProvenance.is_stitched` is set to `True` and `RoutingProvenance.stitch_count` records the number of resume attempts (typically 1, but possible for multiple cascading failures). Telemetry pipelines should treat stitched responses as a separate quality bucket — they are valid outputs but should not be used as training data, golden examples, or quality benchmarks without manual review.

  When any condition fails, `stateful_resume` falls back to `fail_fast` and logs the reason (`unsafe_boundary` | `cross_family` | `cross_provider` | `provider_no_prefill` | `json_mode_active` | `contract_mismatch`).

**The library does not promise transparent recovery.** Cross-provider mid-stream resume is not a solved problem, and pretending otherwise produces silent quality regressions. Callers who need bulletproof streaming should use `fail_fast` and implement their own retry loop with full context on the application side.

---

### 9.9 Governance / Provenance

Every `CompletionResult` includes `RoutingProvenance`:

```python
@dataclass(frozen=True)
class RoutingProvenance:
    policy_version: str
    route_reason_codes: list[str]
    degradation_level: int
    fallback_depth: int
    cache_source: str | None
    token_counter_source: str
    provider_request_id: str | None
    session_id: str | None
    tenant_id: str | None
    failure_mode: str
```

This enables finance, security, and SRE to answer "why was this call sent to this target?" from the routing trace alone.

---

### 9.10 Session Traces (Data Collection Only)

The `session/trace.py` module records session context for each request:

```python
@dataclass
class SessionTrace:
    session_id: str
    turn_number: int
    model_used: str
    provider_used: str
    intent: str
    difficulty_score: float | None
    cost_usd: float
    latency_ms: float
    used_tools: bool
    used_structured_output: bool
    timestamp: float
```

**What this does NOT do (yet):**
- No pinning decisions
- No compaction triggers
- No cache affinity optimization
- No prefix cache strategy selection

These decisions need traffic data. The traces provide that data. After analyzing traces from real workloads, the `session/` module will expand with `pin_manager.py`, `prefix_cache.py`, and `context_compactor.py` — designed around observed patterns rather than speculation.

---

### 9.11 Middleware Chain

Same as v1, plus optional shadow middleware:

Execution order: timeout → retry → shadow (optional) → call.

---

## 10. Composability

Same pattern as v1:

```python
from llm_router import create_router, RouterConfig
from llm_guardrails import GuardrailEngine
from llm_telemetry import instrument

router = create_router(RouterConfig.from_yaml("router.yaml"))
instrumented = instrument(router, telemetry_config)
engine = GuardrailEngine(policies=[default_policy])

async def handle_query(query: str, messages: list[dict], tenant_id: str):
    input_check = await engine.validate_input(query)
    if input_check.blocked:
        return input_check.to_response()

    result = await instrumented.acomplete(
        messages=messages,
        tenant_id=tenant_id,
    )
    # result.provenance is available for telemetry pipeline

    output_check = await engine.validate_output(result.content)
    if output_check.blocked:
        return output_check.to_response()

    return result
```

**What lives in `llm-telemetry` (not here):**
- Scorecards and dashboards
- Champion/challenger experiment analysis
- Threshold drift detection
- Utterance gap analysis
- Provider reliability reports

**What lives in `llm-evals` (not here):**
- Golden prompt benchmark suites
- Offline benchmark runners
- Human review queues
- Quality regression detection

---

## 11. Dependency Summary

```toml
[project]
name = "llm-router"
version = "0.2.0"
requires-python = ">=3.11"
dependencies = [
    "routellm>=0.3",
    "semantic-router>=0.1.5",
    "litellm>=1.40",
    "pydantic>=2.0,<3",
    "pyyaml>=6.0",
    "numpy>=1.25",
    "tiktoken>=0.7",
]

[project.optional-dependencies]
local = ["semantic-router[local]"]
fastembed = ["semantic-router[fastembed]"]
anthropic = ["anthropic>=0.30"]
openai = ["openai>=1.10"]
ollama = ["semantic-router[ollama]"]
serve = ["routellm[serve]"]
eval = ["routellm[eval]"]
redis = ["redis>=5.0"]
pgvector = ["pgvector>=0.2", "asyncpg>=0.29"]
all = ["llm-router[local,anthropic,openai,ollama,serve,eval,redis,pgvector]"]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "pytest-cov>=5.0",
    "ruff>=0.4",
    "mypy>=1.10",
    "respx>=0.21",
]
```

---

## 12. Testing Strategy

### Unit Tests

- **Policy engine:** Tenant allow/deny, budget ceiling, residency filtering, failure mode propagation.
- **Cache scoping:** Cross-tenant isolation, policy version invalidation, model version invalidation.
- **Token accounting:** Provider-native mock vs. tiktoken fallback, headroom calculation.
- **Capability filter:** Parameterized combinations + policy constraints + budget filtering.
- **Intent classifier:** Mock SemanticRouter, verify mapping, fallback to default.
- **Difficulty scorer:** Mock RouteLLM Controller, verify strong/weak selection.
- **Circuit breaker:** State machine transitions.
- **Rate monitor:** Sliding window, proactive rerouting at 90%.
- **Degradation ladder:** Each level in isolation. fail_closed stops at contract boundary.
- **Provider adapters:** Request transformation, cache hint injection, streaming recovery.
- **Provenance:** Completeness (no None where shouldn't be), reason code accuracy.
- **Middleware:** Retry counts, backoff timing, timeout enforcement.

### Integration Tests

- **Policy → cache isolation:** Two tenants, same query. No cross-tenant cache leakage.
- **Full pipeline:** query → policy → cache miss → tokens → filter → classify → score → call → normalize.
- **Degradation:** primary returns 503 → circuit opens → ladder walks → success or fail_closed rejection.
- **Budget enforcement:** expensive model filtered when budget ceiling is low.

---

## 13. Implementation Order

### Phase 1 — Skeleton + Config + Types
Project structure, Pydantic config (all sections), core types, exception hierarchy.
**Deliverable:** `pip install -e .`, config loads, types importable.

### Phase 2 — Difficulty Scoring (Stage 3)
RouteLLM integration. Single Controller from default intent.
**Deliverable:** Strong/weak routing via RouteLLM.

### Phase 3 — Intent Classification (Stage 2)
semantic-router integration. Multi-intent routing.
**Deliverable:** Different query types → different model pairs.

### Phase 4 — Capability Filter + Token Accounting + Normalization
Registry, filter, token counter, response normalizer.
**Deliverable:** Constraints enforced. Accurate tokens. Typed CompletionResult.

### Phase 5 — Policy Engine (Stage 0)
Tenant policies, budget, residency, failure mode.
**Deliverable:** Multi-tenant isolation. Policy-controlled fail modes.

### Phase 6 — Availability + Degradation Ladder (Stage 4)
Circuit breaker, rate monitor, degradation ladder.
**Deliverable:** Structured fallback. fail_closed stops at contract boundary.

### Phase 7 — Provider Adapters
ProviderAdapter protocol + OpenAI, Anthropic, Ollama. Output contracts.
**Deliverable:** Provider-specific optimizations. Tool schema normalization.

### Phase 8 — Cache (Stage 1) + Scoping
Semantic cache with tenant/policy scoping.
**Deliverable:** Cached responses. No cross-tenant leakage.

### Phase 9 — Middleware + Async + Governance
Retry, timeout, shadow middleware. Full async API. Provenance records.
**Deliverable:** Robust error handling. Audit trail.

### Phase 10 — Calibration + Dry-Run
Calibration utilities, `aroute()` inspection.
**Deliverable:** Threshold tuning against real data.

### --- Traffic data checkpoint ---
### Ship. Instrument. Observe. Then:

### Phase 11 — Session Pinning (data-driven)
Analyze session traces. Identify where route instability causes problems. Design pinning rules from observed patterns.

### Phase 12 — Context Compaction (data-driven)
Analyze context length distributions. Set compaction thresholds from real data.

### Phase 13 — Prefix Cache Affinity (data-driven)
Measure cache hit rates per provider. Design affinity rules from observed cache economics.

### Phase 14+ — Portfolio Optimizer (when pair routing limits are hit)
Only after the pair routing core is validated and its limits are understood from production.

---

## 14. Open Questions

1. **Embedding reuse between cache and intent.** Can we extract the embedding from semantic-router and pass it to the cache store? Saves one encoder call per request.

2. **Multi-turn intent classification.** Classify last message only, or include prior context? Recommend: last user message + short summary of prior turns.

3. **RouteLLM router training.** Built-in routers trained on specific pairs. Plan for custom training as Phase 14+.

4. **Concurrent circuit breaker state.** Per-worker is acceptable for most deployments. Add optional Redis-backed breaker later if coordination is needed.

5. **Provider adapter extensibility.** `ProviderAdapter` protocol + `register_adapter(name, adapter)` on the router.

6. **Token counting latency.** Provider-native counting adds an API call. Cache token counts per message hash.

7. **White-box integration with `routellm` and `semantic-router` — RESOLVED as ADR-001 (see Section 16).** Phase A.1 / A.2 requires sharing a single embedding across the cache lookup, the intent classifier, and (potentially) the difficulty scorer. This is now a System Requirement with a defined fallback path, not an open question. The Phase 1 spike must verify that the upstream libraries expose the necessary low-level entry points; if they do not, the implementation must vendor the relevant code paths or contribute upstream patches before Phase 2 can begin.

---

## 15. Scope Decisions Log

| Decision | Rationale |
|---|---|
| Session pinning deferred to Phase 11+ | Need traffic data to design correctly. Recording traces, not making decisions. |
| Context compaction deferred to Phase 12+ | Thresholds are speculative without context length distributions from real workloads. |
| Portfolio optimizer deferred to Phase 14+ | Pair routing is battle-tested. Custom optimizer needs its own eval framework first. |
| Control plane (hot reload, kill switches) excluded | YAML + restart is sufficient for single-consumer. Build when operational pain justifies it. |
| Eval plane (scorecards, benchmarks, review queues) excluded | Consumers of routing data, not routing logic. Belong in `llm-telemetry` / `llm-evals`. |
| Admission control excluded | Infrastructure concern. Circuit breakers + rate awareness are sufficient until traffic problems exist. |
| Shadow routing included (as thin middleware) | Needs routing internals. ~50 lines, not a plane. |
| Policy engine included | Structural decision painful to retrofit. Tenant isolation, budget, residency. |
| Degradation ladder included | Structural decision. Blind rerouting is the wrong default for any contract-sensitive workload. |
| Provider adapters included | Thin normalization is insufficient for tool schema translation, cache hints, structured output. |
| Token accounting included | Accurate counts are required for capability filtering, cost estimation, and context awareness. |
| Governance/provenance included | Metadata schema is cheap to add now, expensive to retrofit. |
| Phase A parallelization (encoder singleton + asyncio.gather) | Linear pipeline added 150ms+ TTFT tax. Encoder is the dominant cost; sharing it across cache and intent halves routing overhead. |
| TokenEstimate vs FinalTokenCount split | "Exact counts before model selection" is a category error — different models use different tokenizers. Routing uses a normalized estimate; billing uses provider-reported counts. |
| Local tokenization only for routing | Provider counting APIs are not faster than local tokenizers. Calling one before inference doubles latency for no benefit. |
| BreakerStateStore protocol with in-memory + Redis | Per-process breakers cause thundering herds in multi-worker deployments. Distributed state is opt-in via protocol, not required. |
| Soft/hard TTL + per-request max_age_seconds | Semantic caches are fuzzy. "BTC price" needs zero staleness; "explain quicksort" tolerates hours. Caller must control freshness per request. |
| Configurable model-version invalidation (soft/hard/none) | Total invalidation on model change wastes money — most cached responses survive minor updates. Regulated workloads can opt into hard eviction. |
| Streaming recovery has two explicit modes (fail_fast default) | Transparent cross-provider mid-stream resume is not a solved problem. The library is honest about its limits rather than producing silent quality regressions. |
| Phase A split into A.1 (independent) and A.2 (encoder-gated) | Cache lookup needs the embedding, so it cannot truly be concurrent with the encoder. Acknowledging the dependency produces accurate latency math instead of wishful thinking. |
| Token estimate is computed twice (coarse + refined) | A single normalized encoder gets eaten by tokenizer drift (cl100k_base vs o200k_base is ~25% on code). Refining against the strong model's tokenizer in Phase B keeps the safety margin honest. |
| `tokenizer` is a required field on every ModelConfig | Silent fallback to a wrong tokenizer is exactly the failure mode the type system should prevent. The router refuses to start if a model has no declared tokenizer. |
| `ToolCapability` is structured, not boolean | "supports_tools" hides parallel-vs-single calls, format differences (anthropic_tools / openai_tools / openai_functions / prompt_injected), and per-model tool count limits. Boolean matching causes runtime failures. |
| CacheStore protocol mandates pre-filtering | Post-filtering on tenant_id after K-NN search causes cache starvation: tenant A's heavy traffic crowds out tenant B's hits. Pre-filtering is a contract requirement, enforced by conformance tests. |
| RedisBreakerStore.trip() uses single-winner CAS | A naive Redis breaker lets all 10 workers race on the same trip event, causing flap. SET NX EX picks one winner per cool-down window; the others respect the existing OPEN state. |
| stateful_resume requires safe-boundary truncation | Resuming on a partial token (`"The capital of Fra"`) produces garbage because tokenizers split the boundary differently. Buffer is truncated to the last newline/sentence/paragraph/code-fence before resume. |
| Cache key includes RequestContractFingerprint | Two semantically identical queries can have different contracts (tools, JSON schema, system prompt). Serving a tool-less response to a tool-requesting caller is a runtime crash. The fingerprint makes the cache safe at the cost of a lower hit rate. |
| CacheEntry stores cached intent + difficulty | Cancelling intent classification on a cache hit erased the telemetry. Storing the original metadata and reconstructing RoutingDecision on hit keeps analytics whole. |
| ResourceManager owns executors; encoder/tokenizer use run_in_executor | `asyncio.gather` does not parallelize CPU-bound work — it serializes it on the event loop and blocks every other coroutine. Without explicit thread/process pool offloading, Phase A.1 is fiction. |
| EventSink protocol replaces naked asyncio.create_task | Fire-and-forget tasks swallow exceptions, drop work at shutdown, and have no backpressure. Background work flows through a bounded sink with explicit error handling. |
| stateful_resume is provider-restricted (Anthropic-only in v1) | OpenAI Chat Completions does not support assistant prefill. Pretending it does would produce silent corruption. The provider matrix is encoded in ProviderAdapter.supports_assistant_prefill(). |
| Two-layer timeouts (per-attempt vs global) | A single "read_timeout" is ambiguous: does it apply to one attempt or the whole request including retries? Splitting into attempt_* and global_* makes both SLAs explicit. |
| retry_partial_streams defaults to false | Retrying a partially-emitted stream produces duplicate output. Streaming requests are idempotent-only by default; opt-in for workloads that tolerate duplication. |
| Candidate Set Expansion (Section 9.5b) | The degradation ladder handles runtime provider failures, but not "the intent's pair was filtered before we even tried." Expansion is a separate 6-step ladder for structural elimination. |
| Three-level budget enforcement (soft/hard/admission) | "Log drift only" is wrong for prepaid and regulated tenants. Admission rejects before the call; hard rejects after the call; soft logs and continues. |
| HybridBreakerStore for production | Pure Redis breaker adds 2-10ms to every routing decision. Hybrid model uses local in-memory reads (O(1)) with async writes and Pub/Sub propagation. Eventually consistent, acceptable for breaker semantics. |
| Pydantic mutable defaults converted to Field(default_factory=...) | `list = []` and `dict = {}` share state across instances in Python — a classic footgun. All collection defaults now use `Field(default_factory=...)`. |
| White-box integration with routellm/semantic-router noted as risk | Sharing the Phase A.1 embedding across both libraries may require bypassing their high-level constructors. Recorded in Open Questions with a fallback plan (accept the duplicate encoder cost in v1 and optimize after measuring). |
| Multi-family tokenization moved to Phase A.1 | Tokenizers are cheap (~1ms each). Computing all configured families concurrently with the encoder turns Phase B refinement into an O(1) dict lookup, saving ~10ms of sequential wall-clock per request. |
| TokenEstimate split into MultiFamilyTokenMap | The previous design re-tokenized in Phase B and called it "refinement." With per-family pre-computation, refinement is just `token_map.for_model(candidate)` — no second tokenizer pass. |
| EmbeddingProvider abstraction (local/sidecar/remote) | Loading BGE-large into 8 Uvicorn workers consumes 12GB just for routing. The router never instantiates encoders directly; production uses sidecar (HF TEI) or remote API to amortize cost. |
| ResourceManager owns the EmbeddingProvider lifecycle | The provider is injected, not constructed. Tests can mock it; production can swap implementations without changing router internals. |
| ADR-001: white-box integration is a Phase 1 spike requirement | The latency story depends on single-pass embedding. The spike must verify that semantic-router and routellm expose vector-in entry points. Vendor or patch upstream if not. |
| ADR-002: embedding provider is pluggable, not hardcoded | Memory cost and operational topology vary by deployment. The library chooses the safe default and documents the production switch. |
| ADR-003: single-pass embedding is a system invariant | The encoder fires exactly once per request. Enforced at type, test, and runtime levels. RoutingProvenance.encoder_invocation_count is the audit field. |
| Folder tree includes common/, availability/stores/, middleware/shadow.py | The architecture relied on heavy-lifters that had no home in the directory layout. Ghost modules are now real modules. |
| ShadowMiddleware example uses EventSink.submit, not asyncio.create_task | The Section 2 design principle now matches the Section 5 example. The contradiction was a leftover from before EventSink was added. |
| RequestContractFingerprint supports system_prompt_template_id | Hashing rendered prompts kills hit rates for any application that injects timestamps, request IDs, or session context. Caller-supplied template IDs preserve cache safety while allowing dynamic substitution. |
| stateful_resume marked EXPERIMENTAL with explicit warning | Even within the supported envelope (Anthropic-only, same family, safe boundary), the feature can produce repetition or premature summarization. Production deployments should not enable it without measuring quality on their workload. |
| RoutingProvenance.is_stitched + stitch_count fields | Stitched responses are valid outputs but should be filtered out of training data, golden examples, and quality benchmarks. Provenance flags make the audit trail explicit. |
| Provider-family lock for stateful_resume is a hard runtime check | Cross-family resume produces silent garbage. The router enforces the lock with a runtime assertion against model_family, not by adapter convention. |
| Budget admission documented as estimate-based, not a semaphore | 10 concurrent requests can each pass admission individually and overshoot collectively. Strict limits require admission + hard reconciliation. The router does NOT serialize against the budget ledger. |
| CacheStore conformance test bundle is part of the protocol contract | Pre-filtering, contract isolation, policy invalidation, TTL semantics, freshness, model versioning, and concurrent inserts all have explicit tests. Third-party stores must pass to be considered valid. |
| ADRs separated from Scope Decisions | ADRs record HOW decisions are implemented; Scope Decisions records WHAT is in/out of scope. Both serve the maintainability of the document across review rounds. |

---

## 16. Architectural Decision Records (ADRs)

ADRs capture decisions that have hard implementation consequences and need to be settled before code is written. Unlike the Scope Decisions Log (which records what is in/out of scope), ADRs record decisions about HOW the in-scope work is done.

### ADR-001: White-Box Integration with Upstream Routing Libraries

**Status:** Accepted; Phase 1 spike required.

**Context:**

The router's latency story (Section 3.1) depends on the encoder firing exactly once per request. The same embedding is reused by:
1. The semantic cache (Stage 1)
2. The intent classifier (Stage 2, which wraps `semantic-router`)
3. Potentially the difficulty scorer (Stage 3, which wraps `routellm` — some RouteLLM router types embed the query as part of scoring)

Both upstream libraries normally compute their own embeddings inside their high-level constructors. `SemanticRouter(query)` re-encodes. `Controller.chat.completions.create()` re-encodes for some router types. If the router uses these convenience APIs, the encoder fires three times per request — and Phase A.1's parallelization claim becomes a lie.

**Decision:**

The "Single Encoder Pass" is a **System Requirement**, not an aspiration. The implementation must verify, in the Phase 1 spike, that both libraries expose low-level "vector-in" entry points that accept a pre-computed embedding. Specifically:

- `semantic-router`: confirm whether `SemanticRouter` or its underlying `Index` accepts a pre-computed query vector for similarity search. If not, identify the lowest-level function in the call stack that does, and call it directly.
- `routellm`: confirm which router types require an embedding (e.g., `mf`, `bert`) versus which don't. For embedding-based routers, identify whether the `Controller` exposes a vector-in path or whether the embedding is computed inside `chat.completions.create()`.

**Phase 1 spike deliverables:**

1. A working prototype that calls both libraries with a pre-computed embedding, no re-encoding.
2. Measurement of the actual latency savings (target: -50ms per request vs. naive triple-encoding).
3. A go/no-go decision based on the prototype.

**Fallback path (if the spike fails):**

If neither library exposes the necessary entry points and upstream contributions are not feasible in the Phase 1 timeline:

1. **Vendor**: copy the relevant call paths from the upstream libraries into `llm_router.intent.vendored` and `llm_router.difficulty.vendored`. This is acceptable for a small surface area but creates a maintenance burden.
2. **Accept double-encoding**: pay the encoder cost twice and document the regression. Acceptable only if the encoder is fast (e.g., a small local model in a thread pool, where the second call adds CPU but not wall-clock time on the event loop). NOT acceptable if the encoder is a remote API call.
3. **Patch upstream**: contribute a `vector_in` parameter to the upstream library and gate the router's release on the patch landing. Highest cost, lowest maintenance burden long-term.

The router logs a `single_pass_embedding_unavailable` warning at startup if the spike has not been verified for the configured library versions.

**Consequences:**

- Phase 1 cannot be considered complete until this spike runs.
- Phase 2 implementation work depends on the spike outcome.
- The integration is brittle to upstream library updates: a refactor in `semantic-router` or `routellm` could break the white-box path. Pin upstream versions and add an integration test that catches re-encoding regressions (it can detect duplicate encoder calls by counting invocations of the `EmbeddingProvider` mock).

---

### ADR-002: Embedding Provider Is Pluggable, Not Hardcoded

**Status:** Accepted.

**Context:**

The naive design loads a local sentence-transformers model into the router process. With BGE-large at ~1.5GB and 8 Uvicorn workers, that's 12GB of RAM consumed by routing alone. For larger encoders or more workers, this becomes the dominant memory cost in the deployment.

**Decision:**

The router never instantiates an encoder directly. All embedding work flows through the `EmbeddingProvider` protocol (Section 3.4). Three implementations ship with the library:

- `LocalEmbeddingProvider` — in-process model. Default for dev/test. Avoid for multi-worker production.
- `SidecarEmbeddingProvider` — shared HTTP sidecar (HuggingFace TEI, BentoML, etc). Recommended for multi-worker production.
- `RemoteAPIEmbeddingProvider` — cloud embedding API. Best for smallest deployments willing to pay per-token.

The `ResourceManager` accepts an `EmbeddingProvider` instance at construction; it does not load models itself.

**Consequences:**

- Production deployments with more than one worker MUST consciously choose between sidecar and remote. The library defaults to local because it works out of the box, but the docs explicitly warn against scaling local past one worker for non-trivial encoders.
- New encoder types (e.g., a future on-device GPU encoder) can be added without changing the router internals.
- Tests can mock the `EmbeddingProvider` directly without monkey-patching transformers internals.

---

### ADR-003: Single-Pass Embedding Is a System Invariant

**Status:** Accepted.

**Context:**

Sections 3 and 14 (in earlier drafts) treated the single encoder pass inconsistently — Section 3 described it as a fact, Section 14 listed it as an open question. This inconsistency made the latency budget unreliable: if the encoder might fire 1, 2, or 3 times depending on integration luck, the documented latency numbers are meaningless.

**Decision:**

The single encoder pass is a **System Invariant**, enforced at three levels:

1. **Type level:** The `EmbeddingProvider` is passed by reference to all consumers (cache, intent, scorer). Each consumer accepts a pre-computed embedding parameter, never the raw text.
2. **Test level:** A unit test counts invocations of a mocked `EmbeddingProvider.encode()` and asserts exactly 1 call per request. Any code change that introduces a second call fails CI.
3. **Runtime level:** The router increments a counter in `RoutingProvenance.encoder_invocation_count`. Telemetry alerts on any value > 1. In dev mode, > 1 raises an exception.

**Fallback:**

If the white-box integration in ADR-001 fails and the implementation must accept double-encoding, ADR-003 is **temporarily relaxed** but logged as a known regression. The runtime assertion is downgraded to a warning, and the latency budget in Section 3.1 is updated to reflect the regression. The team commits to restoring the invariant in a follow-up release.

**Consequences:**

- The latency budget can be trusted as a contract, not a hope.
- Performance regressions caused by accidental re-encoding are caught immediately, not in production.
- The contract is enforceable: "single-pass embedding" stops being a phrase in the docs and becomes a property the test suite proves.