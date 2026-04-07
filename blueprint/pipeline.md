# Routing Pipeline

This file describes how a single request flows through the router: the latency budget, the stage layout, the concurrency rules, the executor model, and the background-work primitive. See [`index.md`](index.md) for the high-level scope and [`components.md`](components.md) for per-component deep dives.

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

The cache-hit case is where parallelization pays off most: a hit at Phase A.2 returns in under 60ms instead of walking the full pipeline. The cache-miss case is dominated by the difficulty scorer, which we cannot avoid without giving up the routing quality it provides. Tokenization is no longer on the critical path — it shares wall-clock time with the encoder in A.1, and Phase B's token step is a constant-time `dict[family] → count` lookup against the `MultiFamilyTokenMap` produced in A.1.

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
│  │                │  │                 │  │ claude*,        │    │
│  │                │  │                 │  │ llama3,         │    │
│  │                │  │                 │  │ deepseek).      │    │
│  │                │  │                 │  │ Phase B will    │    │
│  │                │  │                 │  │ pick the right  │    │
│  │                │  │                 │  │ one in O(1).    │    │
│  │                │  │                 │  │                 │    │
│  │                │  │                 │  │ * = approximate │    │
│  │                │  │                 │  │   (see §9.3)    │    │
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
│  PHASE A.2 — CONCURRENT, GATED ON ENCODER (asyncio.wait)        │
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
│  │                          │  looked-up TokenEstimate +        │
│  │                          │  request feature requirements.    │
│  │                          │  Matches structured tool          │
│  │                          │  capabilities, not just boolean.  │
│  │                          │                                    │
│  │  ↳ If filtering          │
│  │    eliminates the        │
│  │    intent's pair, walk   │
│  │    Candidate Set         │
│  │    Expansion (see        │
│  │    components.md §9.5b). │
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
│  (wrapped by middleware) │  Middleware: timeout → shadow → retry → call.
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

- **The encoder is a process-level singleton.** It fires exactly once per request. Computing the embedding twice is the single biggest avoidable cost in the pipeline. The router increments `RoutingProvenance.encoder_invocation_count` on every encode call; the value MUST be `1` per request, and any value > 1 is a regression caught by the audit field defined in [ADR-003](decisions.md#adr-003-single-pass-embedding-is-a-system-invariant).
- **Phase A.1 is fully concurrent.** Policy eval, encoder pass, and multi-family tokenization share no dependencies and run in parallel via `asyncio.gather`.
- **Tokenization is computed for every configured family in A.1, not just the default.** Tokenizers are cheap (~1ms each on a normal chat message), and we know all the configured model families at config time. Computing counts for all of them concurrently with the encoder turns the Phase B "refinement" into a zero-latency `dict[family] → count` lookup. The cost is more CPU work for tokenizer families that won't be selected; the savings is ~10ms of sequential wall-clock time on every routing decision. For 4 configured families, this is a clear win. (Anthropic Claude is a special case — see [Token Accounting](components.md#93-token-accounting).)
- **Phase A.2 is concurrent but gated.** Cache lookup and intent classification both need the embedding. They run in parallel with each other, but both must wait for A.1's encoder pass to complete. Cache lookup is NOT independent of the encoder — there is no way to do semantic vector search without the query vector. (An exact-match hash cache could run in A.1, but the library does not implement one in v1.)
- **Cache short-circuits Phase B.** If Stage 1 returns a hit, Stage 0 allows it, and the freshness requirement is met, the router cancels any in-flight A.2 work and returns the cached response without entering Phase B.
- **Phase B is sequential because dependencies are real.** The token estimate is now an O(1) lookup (no recompute). Capability filter needs the policy decision AND the looked-up token count for the chosen family. Difficulty scorer needs the intent. Availability check needs the selected model.

**Cancellation primitives.** Two distinct asyncio primitives are used in Phase A.2 and they must not be confused:

1. **Sibling cancellation on cache hit** uses `asyncio.wait([cache_task, intent_task], return_when=asyncio.FIRST_COMPLETED)`. When `cache_task` completes with a hit, the router calls `intent_task.cancel()` and awaits the cancelled task (swallowing `CancelledError`). `asyncio.gather` is unsuitable here because it waits for *all* awaitables before returning.
2. **Cache write protection** uses `asyncio.shield(cache.put(...))` so that a request cancellation (e.g., client disconnect after the response was already produced) does not abort the cache write that's already in flight. This is the only place `shield` appears in the pipeline. Earlier drafts conflated `shield` with sibling cancellation; `shield` does the *opposite* of cancelling — it protects the inner task from cancellation propagating in.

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

The `ResourceManager` owns the lifecycle of the embedding provider, the tokenizer pool, the breaker store's background tasks, and the executors. It does NOT instantiate embedding models directly — it accepts an `EmbeddingProvider` instance and a `model_catalog` (the validated `dict[str, ModelConfig]` from `RouterConfig.models`) and manages their lifetime:

```python
class ResourceManager:
    """
    Owns the lifecycle of CPU-bound resources: embedding provider,
    tokenizer pool, breaker-store background tasks, and the executors that
    dispatch work to them. Initialized at router startup, torn down on
    shutdown. Multi-worker deployments instantiate one ResourceManager per
    worker process.
    """
    def __init__(
        self,
        config: ResourceConfig,
        embedding_provider: EmbeddingProvider,
        model_catalog: dict[str, ModelConfig],
        breaker_store: BreakerStateStore,
    ) -> None:
        # Thread pool for tokenizers and lightweight CPU work.
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=config.cpu_executor_workers,
            thread_name_prefix="llm-router-cpu",
        )
        self._embedding_provider = embedding_provider
        self._tokenizer_registry = TokenizerRegistry(model_catalog)
        self._breaker_store = breaker_store

    async def start(self) -> None:
        # Hybrid breaker store launches its pub/sub loop here. In-memory
        # and pure-Redis stores no-op.
        await self._breaker_store.start()

    async def encode(self, text: str) -> list[float]:
        # Delegates to the provider — could be local (executor-wrapped),
        # sidecar (HTTP), or remote API (HTTP).
        return await self._embedding_provider.encode(text)

    async def count_tokens_all_families(self, text: str) -> MultiFamilyTokenMap:
        loop = asyncio.get_running_loop()
        # Deterministic ordering: tuple, not set. Iteration order matches
        # the zip below across runs and across Python versions.
        families: tuple[str, ...] = self._tokenizer_registry.families()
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
            counts={
                f: TokenEstimate(
                    estimated_input_tokens=c.input_tokens,
                    estimated_output_tokens=c.output_tokens,
                    reasoning_headroom_tokens=c.headroom,
                    estimated_total_context=c.total,
                    encoder_used=f,
                    is_approximate=self._tokenizer_registry.is_approximate(f),
                )
                for f, c in zip(families, counts)
            },
            families_computed=families,
        )

    async def shutdown(self) -> None:
        await self._breaker_store.stop()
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

`ShadowMiddleware` is installed *outside* retry in the middleware chain, so the `result` it observes is the final result for the request, not a per-attempt observation. See [Middleware Chain](components.md#911-middleware-chain) for the full ordering.
