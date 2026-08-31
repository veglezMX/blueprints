# Decisions, Process, and Architecture Records

This file collects everything that doesn't fit in [`pipeline.md`](pipeline.md), [`api-and-config.md`](api-and-config.md), or [`components.md`](components.md): the package folder layout, the dependency declarations, the test strategy, the phased implementation order, open questions, the running scope decisions log, and the Architectural Decision Records (ADRs).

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
│       ├── common/                      # Cross-cutting infrastructure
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
│       │   ├── counter.py             # TokenCounter: registry-based dispatch
│       │   ├── budget.py              # TokenEstimate: input/output/headroom (per-family)
│       │   ├── strategy.py            # TokenCountStrategy enum + load_tokenizer()
│       │   └── estimator.py           # tiktoken-based fallback for LOCAL_APPROXIMATE
│       │
│       ├── tokenizers/                  # Vendored tokenizer assets
│       │   ├── __init__.py
│       │   ├── LICENSE.md             # Llama 3 community license + DeepSeek model license
│       │   ├── llama3/
│       │   │   └── tokenizer.model    # Loaded via tiktoken.load_tiktoken_bpe()
│       │   └── deepseek/
│       │       └── tokenizer.json     # Loaded via tokenizers.Tokenizer.from_file()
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
│       │   └── stores/                 # State storage backends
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
    ├── cache_conformance.py             # Public conformance suite for CacheStore implementations
    ├── policy/
    │   ├── test_engine.py
    │   ├── test_tenant.py
    │   └── test_budget.py
    ├── cache/
    │   ├── test_semantic_cache.py
    │   └── test_scoping.py
    ├── token_accounting/
    │   ├── test_counter.py
    │   └── test_strategy.py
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
    │   ├── test_degradation.py
    │   └── test_hybrid_breaker.py
    ├── providers/
    │   ├── test_openai_adapter.py
    │   ├── test_anthropic_adapter.py
    │   └── test_contracts.py
    └── middleware/
        └── test_retry.py
```

**Vendored tokenizer assets** ship with the package under `src/llm_router/tokenizers/`. Their licensing is documented in `tokenizers/LICENSE.md` (Llama 3 community license, DeepSeek model license). The runtime loaders for these assets live in `token_accounting/strategy.py` (`load_tokenizer()`).

**Module count: ~30** (vs. v1's ~20, vs. over-scoped v2's ~42+). The new modules over v1 are all structural decisions that are painful to retrofit: policy engine, cache scoping, token accounting (with the strategy module), tokenizer asset folder, degradation ladder + state stores, provider adapters, output contracts, provenance, and session traces. Everything else is deferred.

---

## 11. Dependency Summary

```toml
[project]
name = "llm-router"
version = "0.2.0"
requires-python = ">=3.11"
dependencies = [
    # routellm 0.2.0 is the latest PyPI release (2024-07). Move to >=0.3 once
    # upstream cuts a release that includes the white-box vector-in entry
    # points required by ADR-001. Until then this is the satisfiable upper
    # bound — pinning >=0.3 produces an unresolvable environment.
    "routellm>=0.2,<0.3",
    # semantic-router 0.1.x is the current series. ADR-001 requires an
    # explicit upper bound so the white-box integration is not silently
    # broken by an upstream refactor.
    "semantic-router>=0.1.5,<0.2",
    "litellm>=1.40",
    "pydantic>=2.0,<3",
    "pyyaml>=6.0",
    "numpy>=1.25",
    "tiktoken>=0.7",
    # tokenizers is required to load the DeepSeek HF-format tokenizer.json
    # bundled under src/llm_router/tokenizers/deepseek/. tiktoken alone is
    # insufficient because the DeepSeek tokenizer is not a tiktoken BPE.
    "tokenizers>=0.20",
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
- **Cache scoping:** Cross-tenant isolation, policy version invalidation, model version invalidation. The library ships `tests/cache_conformance.py` as a public test module — see [Semantic Cache](components.md#92-semantic-cache-stage-1) for the conformance bundle contents.
- **Token accounting:** Per-strategy fixtures for `LOCAL_EXACT` (cl100k_base, o200k_base, llama3, deepseek) and `LOCAL_APPROXIMATE` (claude). Verify `is_approximate` propagation and the widened safety margin in the capability filter.
- **Capability filter:** Parameterized combinations + policy constraints + budget filtering. Margin selection between exact and approximate estimates.
- **Intent classifier:** Mock SemanticRouter, verify mapping, fallback to default.
- **Difficulty scorer:** Mock RouteLLM Controller, verify strong/weak selection.
- **Circuit breaker:** State machine transitions.
- **Rate monitor:** Sliding window, proactive rerouting at 90%.
- **HybridBreakerStore:** Single-winner CAS on `trip()`, losing-race local refresh from Redis, pub/sub propagation to peer workers, `start()` / `stop()` lifecycle.
- **Degradation ladder:** Each level in isolation. fail_closed stops at contract boundary.
- **Candidate set expansion:** Each step in isolation. fail_closed restricted to step 1 (only when family + contract match) and step 2.
- **Provider adapters:** Request transformation, cache hint injection, streaming recovery.
- **Provenance:** Completeness (no None where shouldn't be), reason code accuracy, `dataclasses.replace`-based post-call population.
- **Middleware:** Retry counts, backoff timing, timeout enforcement. **Order test:** confirm that with retry configured for 3 attempts, ShadowMiddleware fires exactly once (not three times).

### Integration Tests

- **Policy → cache isolation:** Two tenants, same query. No cross-tenant cache leakage.
- **Full pipeline:** query → policy → cache miss → tokens → filter → classify → score → call → normalize.
- **Degradation:** primary returns 503 → circuit opens → ladder walks → success or fail_closed rejection.
- **Budget enforcement:** expensive model filtered when budget ceiling is low.
- **Encoder invocation count:** assert exactly one `EmbeddingProvider.encode()` call per request, enforcing [ADR-003](#adr-003-single-pass-embedding-is-a-system-invariant).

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
Registry, filter, multi-family token strategies (`LOCAL_EXACT` + `LOCAL_APPROXIMATE`), response normalizer.
**Deliverable:** Constraints enforced. Per-family token estimates with strategy-aware safety margin. Typed CompletionResult.

### Phase 5 — Policy Engine (Stage 0)
Tenant policies, budget, residency, failure mode.
**Deliverable:** Multi-tenant isolation. Policy-controlled fail modes.

### Phase 6 — Availability + Degradation Ladder (Stage 4)
Circuit breaker, rate monitor, degradation ladder, candidate set expansion.
**Deliverable:** Structured fallback. fail_closed stops at contract boundary. fail_closed expansion respects family + contract lock.

### Phase 7 — Provider Adapters
ProviderAdapter protocol + OpenAI, Anthropic, Ollama. Output contracts. `supports_assistant_prefill()` matrix wired up.
**Deliverable:** Provider-specific optimizations. Tool schema normalization.

### Phase 8 — Cache (Stage 1) + Scoping
Semantic cache with tenant/policy scoping. Public conformance bundle.
**Deliverable:** Cached responses. No cross-tenant leakage. Conformance suite passes for the in-memory default.

### Phase 9 — Middleware + Async + Governance
Retry, timeout, shadow middleware (installed *outside* retry — see [§9.11](components.md#911-middleware-chain)). Full async API. Provenance records via `dataclasses.replace`.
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

1. **Embedding reuse between cache and intent.** Can we extract the embedding from semantic-router and pass it to the cache store? Saves one encoder call per request. Tracked in [ADR-001](#adr-001-white-box-integration-with-upstream-routing-libraries).

   **Research finding (2026-04):** *Resolved for the cache ↔ intent path.* `semantic-router` already exposes a public vector-in API: `BaseRouter.__call__(text=None, vector=None, ...)` and `acall(...)` short-circuit `_encode()` when `vector` is supplied (`semantic_router/routers/base.py:571,792,598` at tag `v0.1.12`, present and identical since `v0.1.5`). The lowest-level vector-only call is `index.query(vector=...)` in `semantic_router/index/base.py:234`, implemented by every concrete index (Local, Pinecone, Qdrant, Postgres, HybridLocal). The `encoder` is also injectable via `SemanticRouter(encoder=...)`, so the same `DenseEncoder` instance can back the cache, the index build, and the routing call. **Caveat:** dynamic routes with `function_schemas` still require `text` to be passed alongside `vector` (`base.py:658`), but the encoder is bypassed in either case. No vendoring or upstream patch is needed for the intent stage.

2. **Multi-turn intent classification.** Classify last message only, or include prior context? Recommend: last user message + short summary of prior turns.

   **Research finding (2026-04):** The current recommendation is consistent with the broader RAG/routing literature; semantic-router itself publishes no first-party multi-turn guidance. Concrete refinements drawn from LangChain's `ConversationalRetrievalChain` (`condense_question_prompt`), Zep's intent-router post, and vLLM Semantic Router's `include_history` flag:
   - **Prefer a condensed standalone query** (one cheap LLM call) over a raw rolling summary when the follow-up is short or anaphoric ("yes", "size 9", "the second one"). Pure last-message routing fails this case.
   - **Cap any summary tightly** (~200–400 tokens). Practitioner reports note that excess prior context dilutes the embedding and hurts route precision.
   - **For guardrail / jailbreak intents specifically**, prefer full multi-turn context — multi-turn attacks are the recall-sensitive case where dropping history is dangerous.
   - **Hybrid is fine**: last 1–3 turns verbatim + summary of older history covers most cases without an extra LLM hop.

3. **RouteLLM router training.** Built-in routers trained on specific pairs. Plan for custom training as Phase 14+.

   **Research finding (2026-04):** All shipped RouteLLM routers (`mf_gpt4_augmented`, `bert_gpt4_augmented`, `causal_llm_gpt4_augmented`) were trained on the pair **`gpt-4-1106-preview` (strong) / `mixtral-8x7b-instruct-v0.1` (weak)** using ~55k Chatbot Arena battles (`lmsys/lmsys-arena-human-preference-55k`) augmented with `routellm/gpt4_judge_battles`. The README explicitly claims these routers generalize to other model pairs without retraining, which justifies deferring custom training. Custom training is **ad-hoc**: no CLI, no top-level `train.py`. The only in-repo path is the `__main__` block in `routellm/routers/matrix_factorization/train_matrix_factorization.py` (defaults: `dim=128`, `batch_size=64`, `num_epochs=100`, `lr=3e-4`), which expects a JSON of pairwise battles plus a `.npy` of pre-computed prompt embeddings keyed by `idx`. `causal_llm` training lives in an external Anyscale notebook. **The library has been dormant since Aug 2024** (latest PyPI is `0.2.0` from 2024-07-08; HEAD commit is 2024-08-09 with no breaking changes). This reinforces the Phase 14+ deferral.

4. **Concurrent circuit breaker state.** Per-worker is acceptable for most deployments. The hybrid store covers the multi-worker case; deeper coordination (e.g., distributed half-open probes) may emerge from production data.

5. **Provider adapter extensibility.** `ProviderAdapter` protocol + `register_adapter(name, adapter)` on the router.

6. **Token counting latency.** REMOTE strategy is gated on "expected wall-clock ≤ encoder pass" — but the router currently estimates this from a static config value. A future enhancement could measure actual `count_tokens` latency over a rolling window and downgrade dynamically.

   **Research finding (2026-04):** Anthropic's `POST /v1/messages/count_tokens` endpoint is free and has its own rate limit pool independent of Messages (Tier 1 = 100 RPM, Tier 4 = 8,000 RPM), but **latency scales linearly or worse with payload size**: measured ~103 ms server-time at ~10 messages vs. ~1,514 ms at ~73 messages (~14.7×) per `anthropics/claude-code#12952`. This confirms the static-config gate is unsafe for long conversations and that the rolling-window downgrade is the right future enhancement. No alternative local Claude 3+ tokenizer has appeared.

7. **Approximate scale factor for Claude.** The default `approximate_scale_factor_claude = 1.15` is empirical and based on a small sample. Calibration utilities should let consumers re-fit it against their own corpora and update the value in YAML. Tracked in [ADR-004](#adr-004-claude-tokenization-uses-local_approximate-not-local_exact).

   **Research finding (2026-04):** Anthropic publishes **no official ratio** between Claude's tokenizer and `cl100k_base`. The most concrete community number is Propel's 2025 token-counting guide, which reports `cl100k_base` has "up to ~12%" error as a Claude approximation (no per-corpus breakdown given). The direction of the `× 1.15` correction is consistent with that bound, but it is **not empirically anchored** to a published benchmark — treat it as a defensible educated guess. Practical guidance for the calibration utility:
   - Sample real production prompts and call `messages.count_tokens` once per sample to fit the factor offline.
   - Code typically drifts more than English prose between BPEs; consider a slightly higher factor (closer to 1.18–1.20) for code-heavy workloads.
   - The legacy local Claude 1/2 tokenizer was removed from `anthropic-sdk-python` in `0.39.0` (Dec 18, 2024). Community packages (`Xenova/claude-tokenizer`, etc.) remain Claude 1/2-era reverse engineering and must not be shipped.

8. **White-box integration with `routellm` and `semantic-router`.** Resolved as [ADR-001](#adr-001-white-box-integration-with-upstream-routing-libraries). Phase A.1 / A.2 requires sharing a single embedding across the cache lookup, the intent classifier, and (potentially) the difficulty scorer. The Phase 1 spike must verify that the upstream libraries expose the necessary low-level entry points; if they do not, the implementation must vendor the relevant code paths or contribute upstream patches before Phase 2 can begin.

   **Research finding (2026-04):** *Half-resolved.* The Phase 1 spike for `semantic-router` is unnecessary — the vector-in API exists (see Q1). The spike for `routellm` is **negative**:
   - **No public vector-in API.** `Controller.__init__`, `Controller.route(prompt: str, ...)` (`routellm/controller.py:132`), `Controller.completion`/`acompletion` (which extracts `messages[-1]["content"]` at `controller.py:110`), and every router subclass accept text only. There is no `vector=`, `query_embedding=`, or equivalent on any public surface.
   - **The `mf` router (the recommended default) re-embeds inside `MFModel.forward()`** at `routellm/routers/matrix_factorization/model.py:112-117`, calling `OPENAI_CLIENT.embeddings.create(input=[prompt], model="text-embedding-3-small")`. The embedding call is fused with the `text_proj` projection in the same function — there is no lower-level vector-in path to call.
   - **Encoder is hard-coded.** `OPENAI_CLIENT = OpenAI()` is a module-level global in `routellm/routers/similarity_weighted/utils.py:11`; the model is hard-coded to `text-embedding-3-small` (1536-dim) in both `MFModel.__init__` and `SWRankingRouter.__init__`. There is no constructor argument or setter to swap it. `bert` and `causal_llm` use HuggingFace token IDs and never expose a sentence embedding to share.
   - **Dimensionality lock.** Even if we monkey-patched `forward()` to accept a precomputed vector, the published `mf_gpt4_augmented` checkpoint's `text_proj` layer expects a 1536-dim OpenAI embedding. Sharing a vector requires the project-wide encoder to also be `text-embedding-3-small`, OR retraining `text_proj` against the project encoder — which collides with the "custom training is ad-hoc" finding in Q3.
   - **Library is dormant** (last commit 2024-08-09; PyPI `0.2.0` since 2024-07-08), reducing the value of an upstream contribution.

   **Implications for ADR-001:** the cache ↔ intent leg meets the single-pass invariant cleanly. The difficulty-scoring leg does not, and the realistic options are:
   1. **Accept double-encoding** for the difficulty scorer when the project encoder is *not* OpenAI `text-embedding-3-small`. Cost is one extra OpenAI API call per routing decision (network-bound). The latency budget in [§3.1](pipeline.md#31-latency-budget-why-parallelization-matters) must record this as a known regression on non-OpenAI deployments.
   2. **Adopt OpenAI `text-embedding-3-small` as the project-wide encoder** (or as a parallel encoder used only for difficulty scoring) so the existing `mf_gpt4_augmented` checkpoint can consume our vector via a small monkey-patch (~6 lines in `MFModel.forward()`). Still not a supported API and creates an upstream pin risk.
   3. **Bypass the `mf` router** and use `bert` or `causal_llm` (no shared embedding, but also no extra OpenAI call — the cost moves to a local HuggingFace forward pass). Requires re-validating the strong/weak quality claim.
   4. **Vendor `MFModel` into `llm_router.difficulty.vendored`** with a vector-in `forward()`. Small surface area (~one file), but locks the project to a stale upstream that hasn't moved in 18+ months.

   The decision matrix above replaces the original "Phase 1 spike to verify" framing — verification is done.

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
| Shadow installed *outside* retry, not inside | Per-attempt shadowing multiplies cost by retry count and corrupts comparison telemetry. The chain is `timeout → shadow → retry → call`. |
| Policy engine included | Structural decision painful to retrofit. Tenant isolation, budget, residency. |
| Degradation ladder included | Structural decision. Blind rerouting is the wrong default for any contract-sensitive workload. |
| Provider adapters included | Thin normalization is insufficient for tool schema translation, cache hints, structured output. |
| Token accounting included | Accurate counts are required for capability filtering, cost estimation, and context awareness. |
| Governance/provenance included | Metadata schema is cheap to add now, expensive to retrofit. |
| Phase A parallelization (encoder singleton + asyncio.gather) | Linear pipeline added 150ms+ TTFT tax. Encoder is the dominant cost; sharing it across cache and intent halves routing overhead. |
| TokenEstimate vs FinalTokenCount split | "Exact counts before model selection" is a category error — different models use different tokenizers. Routing uses a per-family estimate; billing uses provider-reported counts. |
| Local tokenization on the critical path only | Provider counting APIs are not faster than local tokenizers. Calling one before inference doubles latency for no benefit. The REMOTE strategy is allowed in Phase A.1 only when its expected wall-clock ≤ the encoder pass. |
| Local Claude tokenization replaced with documented `LOCAL_APPROXIMATE` strategy | No local Claude 3+ tokenizer exists. The router uses `cl100k_base × 1.15` and widens the safety margin from 0.90 → 0.80 for approximate estimates. Tenants needing exact counts opt into the `REMOTE` strategy in Phase A.1. See [ADR-004](#adr-004-claude-tokenization-uses-local_approximate-not-local_exact). |
| Tokenizers package added as a hard dependency | DeepSeek (and any future HF-format BPE) cannot be loaded by tiktoken. Llama 3 still loads via `tiktoken.load_tiktoken_bpe`, but DeepSeek requires the `tokenizers` library. |
| BreakerStateStore protocol with in-memory + Redis + hybrid | Per-process breakers cause thundering herds in multi-worker deployments. Distributed state is opt-in via protocol, not required. Hybrid is the production default — pure Redis adds 2-10ms to every request. |
| BreakerStateStore exposes `start()` / `stop()` lifecycle hooks | Earlier draft defined `HybridBreakerStore._pubsub_loop` but never started it. Without a lifecycle hook the hybrid store silently degrades to per-worker. ResourceManager wires `start()` / `stop()` into router init / shutdown. |
| HybridBreakerStore.trip() returns bool, not None | The single-winner CAS needs to communicate the winner to the caller so it can publish the state change. Protocol now returns bool; in-memory implementation always returns True. |
| HybridBreakerStore losing-race path refreshes local from Redis | The losing worker already observed the failure that triggered THIS trip attempt. Don't wait for Pub/Sub to catch us up — read the canonical state from Redis on the same code path so the worker doesn't keep hammering the dead provider. |
| Soft/hard TTL + per-request max_age_seconds | Semantic caches are fuzzy. "BTC price" needs zero staleness; "explain quicksort" tolerates hours. Caller must control freshness per request. |
| Configurable model-version invalidation (soft/hard/none) | Total invalidation on model change wastes money — most cached responses survive minor updates. Regulated workloads can opt into hard eviction. |
| Streaming recovery has two explicit modes (fail_fast default) | Transparent cross-provider mid-stream resume is not a solved problem. The library is honest about its limits rather than producing silent quality regressions. |
| Phase A split into A.1 (independent) and A.2 (encoder-gated) | Cache lookup needs the embedding, so it cannot truly be concurrent with the encoder. Acknowledging the dependency produces accurate latency math instead of wishful thinking. |
| `tokenizer` and `tokenizer_strategy` are required fields on every ModelConfig | Silent fallback to a wrong tokenizer is exactly the failure mode the type system should prevent. The router refuses to start if a model has no declared tokenizer or strategy. |
| `ToolCapability` is structured, not boolean | "supports_tools" hides parallel-vs-single calls, format differences (anthropic_tools / openai_tools / openai_functions / prompt_injected), and per-model tool count limits. Boolean matching causes runtime failures. |
| CacheStore protocol mandates pre-filtering | Post-filtering on tenant_id after K-NN search causes cache starvation: tenant A's heavy traffic crowds out tenant B's hits. Pre-filtering is a contract requirement, enforced by conformance tests. |
| RedisBreakerStore.trip() uses single-winner CAS | A naive Redis breaker lets all 10 workers race on the same trip event, causing flap. SET NX EX picks one winner per cool-down window; the others respect the existing OPEN state and refresh local from Redis. |
| stateful_resume requires safe-boundary truncation | Resuming on a partial token (`"The capital of Fra"`) produces garbage because tokenizers split the boundary differently. Buffer is truncated to the last newline/sentence/paragraph/code-fence before resume. |
| Cache key includes RequestContractFingerprint | Two semantically identical queries can have different contracts (tools, JSON schema, system prompt). Serving a tool-less response to a tool-requesting caller is a runtime crash. The fingerprint makes the cache safe at the cost of a lower hit rate. |
| CacheEntry stores cached intent + difficulty | Cancelling intent classification on a cache hit erased the telemetry. Storing the original metadata and reconstructing RoutingDecision on hit keeps analytics whole. |
| ResourceManager owns executors; encoder/tokenizer use run_in_executor | `asyncio.gather` does not parallelize CPU-bound work — it serializes it on the event loop and blocks every other coroutine. Without explicit thread/process pool offloading, Phase A.1 is fiction. |
| ResourceConfig is a real Pydantic model | Earlier draft referenced `ResourceConfig` in `ResourceManager.__init__` without defining it. The type now lives in §7.2 with `cpu_executor_workers` and `process_executor_workers`. |
| EventSink protocol replaces naked asyncio.create_task | Fire-and-forget tasks swallow exceptions, drop work at shutdown, and have no backpressure. Background work flows through a bounded sink with explicit error handling. |
| stateful_resume is provider-restricted (Anthropic-only in v1) | OpenAI Chat Completions does not support assistant prefill. Pretending it does would produce silent corruption. The provider matrix is encoded in `ProviderAdapter.supports_assistant_prefill()`. |
| Two-layer timeouts (per-attempt vs global) | A single "read_timeout" is ambiguous: does it apply to one attempt or the whole request including retries? Splitting into attempt_* and global_* makes both SLAs explicit. |
| retry_partial_streams defaults to false | Retrying a partially-emitted stream produces duplicate output. Streaming requests are idempotent-only by default; opt-in for workloads that tolerate duplication. |
| Candidate Set Expansion ([§9.5b](components.md#95b-candidate-set-expansion-when-the-intent-pair-is-eliminated)) | The degradation ladder handles runtime provider failures, but not "the intent's pair was filtered before we even tried." Expansion is a separate 6-step ladder for structural elimination. |
| fail_closed expansion uses family + contract lock at step 1 | Earlier spec allowed step 1 unconditionally for fail_closed, but step 1 already crosses providers in the example catalog (anthropic→openai). Tightened to require matching `model_family` and `contract_class`, mirroring the cross-family lock used by `stateful_resume`. Callers can still opt out per-request via `requirements={"allow_cross_family_fallback": True}`. |
| Three-level budget enforcement (soft/hard/admission) | "Log drift only" is wrong for prepaid and regulated tenants. Admission rejects before the call; hard rejects after the call; soft logs and continues. |
| HybridBreakerStore for production | Pure Redis breaker adds 2-10ms to every routing decision. Hybrid model uses local in-memory reads (O(1)) with async writes and Pub/Sub propagation. Eventually consistent, acceptable for breaker semantics. |
| Pydantic mutable defaults converted to `Field(default_factory=...)` | Pydantic v2 deep-copies mutable defaults per instance, so this is a code-style convention — not a correctness fix. Convention is enforced repo-wide for consistency and to make the construction site explicit at the field declaration. |
| White-box integration with routellm/semantic-router noted as risk | Sharing the Phase A.1 embedding across both libraries may require bypassing their high-level constructors. Recorded in [ADR-001](#adr-001-white-box-integration-with-upstream-routing-libraries) with a fallback plan. |
| `routellm>=0.2,<0.3` and `semantic-router>=0.1.5,<0.2` | routellm latest is 0.2.0; >=0.3 is unsatisfiable. semantic-router needs an upper bound per ADR-001's pinning requirement. Both will move when the white-box integration spike lands. |
| Multi-family tokenization moved to Phase A.1 | Tokenizers are cheap (~1ms each). Computing all configured families concurrently with the encoder turns Phase B refinement into an O(1) dict lookup, saving ~10ms of sequential wall-clock per request. |
| TokenEstimate split into MultiFamilyTokenMap | The previous design re-tokenized in Phase B and called it "refinement." With per-family pre-computation, refinement is just `token_map.for_model(candidate)` — no second tokenizer pass. |
| `MultiFamilyTokenMap.families_computed` is a tuple, not a set | Iteration order across `set` is consistent within a single Python run but not guaranteed across versions. The tuple makes the order deterministic and matches the `zip(families, counts)` site in `count_tokens_all_families`. |
| EmbeddingProvider abstraction (local/sidecar/remote) | Loading BGE-large into 8 Uvicorn workers consumes 12GB just for routing. The router never instantiates encoders directly; production uses sidecar (HF TEI) or remote API to amortize cost. |
| ResourceManager owns the EmbeddingProvider lifecycle | The provider is injected, not constructed. Tests can mock it; production can swap implementations without changing router internals. |
| EncoderConfig "legacy alias" removed | Earlier draft kept a `EncoderConfig = EmbeddingProviderConfig` shim for "backwards compatibility" — but this is the first release of the v2 design. The alias was dead code. `RouterConfig.encoder` now uses `EmbeddingProviderConfig` directly. |
| `RoutingProvenance` defined exactly once | Earlier draft re-declared the dataclass in §9.9 with a different schema (missing `encoder_invocation_count`, `is_stitched`, `stitch_count`, `expansion_step`, `expansion_reason`, `routing_encoder`). The single canonical definition lives in `api-and-config.md` §8 and is referenced from §9.9. |
| Frozen dataclasses use `dataclasses.replace` for post-call fields | `RoutingProvenance.provider_request_id` and `RoutingDecision.final_token_count` are populated AFTER the LLM call returns. Both types stay `frozen=True`; the post-call instance is constructed via `dataclasses.replace(...)`. No `object.__setattr__` escape hatch. |
| `Usage.cached_input_tokens` always set, never None | The field is `int` (non-optional). Providers without prompt caching report `0`. The convention is documented on the type definition. |
| `asyncio.shield` is reserved for cache write protection | Earlier draft listed `gather + shield` as the "cancellation primitive" for short-circuit. `shield` does the opposite of cancelling — it prevents cancellation propagating through. Sibling cancellation uses `asyncio.wait(..., FIRST_COMPLETED)` + explicit `task.cancel()`. `shield` only wraps the cache `put` so client disconnects don't drop the write. |
| ADR-001: white-box integration is a Phase 1 spike requirement | The latency story depends on single-pass embedding. The spike must verify that semantic-router and routellm expose vector-in entry points. Vendor or patch upstream if not. |
| ADR-002: embedding provider is pluggable, not hardcoded | Memory cost and operational topology vary by deployment. The library chooses the safe default and documents the production switch. |
| ADR-003: single-pass embedding is a system invariant | The encoder fires exactly once per request. Enforced at type, test, and runtime levels. `RoutingProvenance.encoder_invocation_count` is the audit field. |
| ADR-004: Claude tokenization uses `LOCAL_APPROXIMATE`, not `LOCAL_EXACT` | No local Claude 3+ tokenizer exists. The router scales `cl100k_base` and widens the safety margin; tenants needing exact counts opt into REMOTE in Phase A.1. |
| Folder tree includes `common/`, `availability/stores/`, `tokenizers/`, `middleware/shadow.py` | The architecture relied on heavy-lifters that had no home in the directory layout. Ghost modules are now real modules. |
| ShadowMiddleware example uses `EventSink.submit`, not `asyncio.create_task` | The [§2 design principles](index.md#2-design-principles) now match the [§5 shadow example](index.md#shadow-routing--the-exception). The contradiction was a leftover from before EventSink was added. |
| RequestContractFingerprint supports `system_prompt_template_id` | Hashing rendered prompts kills hit rates for any application that injects timestamps, request IDs, or session context. Caller-supplied template IDs preserve cache safety while allowing dynamic substitution. |
| stateful_resume marked EXPERIMENTAL with explicit warning | Even within the supported envelope (Anthropic-only, same family, safe boundary), the feature can produce repetition or premature summarization. Production deployments should not enable it without measuring quality on their workload. |
| RoutingProvenance.is_stitched + stitch_count fields | Stitched responses are valid outputs but should be filtered out of training data, golden examples, and quality benchmarks. Provenance flags make the audit trail explicit. |
| Provider-family lock for stateful_resume is a hard runtime check | Cross-family resume produces silent garbage. The router enforces the lock with a runtime assertion against `model_family`, not by adapter convention. |
| Budget admission documented as estimate-based, not a semaphore | 10 concurrent requests can each pass admission individually and overshoot collectively. Strict limits require admission + hard reconciliation. The router does NOT serialize against the budget ledger. |
| CacheStore conformance test bundle is part of the protocol contract | Pre-filtering, contract isolation, policy invalidation, TTL semantics, freshness, model versioning, and concurrent inserts all have explicit tests. Third-party stores must pass to be considered valid. |
| ADRs separated from Scope Decisions | ADRs record HOW decisions are implemented; Scope Decisions records WHAT is in/out of scope. Both serve the maintainability of the document across review rounds. |

---

## 16. Architectural Decision Records (ADRs)

ADRs capture decisions that have hard implementation consequences and need to be settled before code is written. Unlike the Scope Decisions Log (which records what is in/out of scope), ADRs record decisions about HOW the in-scope work is done.

### ADR-001: White-Box Integration with Upstream Routing Libraries

**Status:** Accepted; Phase 1 spike **partially complete** (2026-04). `semantic-router` verified — public vector-in API exists. `routellm` verified — no vector-in API, encoder hard-coded; one of the four fallback options below must be chosen before Phase 2 implementation begins.

**Context:**

The router's [latency story](pipeline.md#31-latency-budget-why-parallelization-matters) depends on the encoder firing exactly once per request. The same embedding is reused by:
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

**Spike outcome (2026-04):**

- `semantic-router` ≥ 0.1.5 ships a public `BaseRouter.__call__(text=None, vector=None, ...)` and `acall(...)` that bypass the encoder when `vector` is supplied. Lowest-level entry point: `index.query(vector=...)`. Encoder is also injectable. **No vendoring or upstream patch required.** See [Open Question 1](#14-open-questions) for source citations.
- `routellm` exposes **no** vector-in path. The recommended `mf` router re-embeds inside `MFModel.forward()` via a hard-coded OpenAI `text-embedding-3-small` call (`routellm/routers/matrix_factorization/model.py:112-117`). Encoder is hard-coded at module scope (`routellm/routers/similarity_weighted/utils.py:11`). Library is dormant since 2024-08. The fallback options below now apply specifically to the difficulty-scoring leg.

**Fallback path (if the spike fails):**

If neither library exposes the necessary entry points and upstream contributions are not feasible in the Phase 1 timeline:

1. **Vendor**: copy the relevant call paths from the upstream libraries into `llm_router.intent.vendored` and `llm_router.difficulty.vendored`. This is acceptable for a small surface area but creates a maintenance burden.
2. **Accept double-encoding**: pay the encoder cost twice and document the regression. Acceptable only if the encoder is fast (e.g., a small local model in a thread pool, where the second call adds CPU but not wall-clock time on the event loop). NOT acceptable if the encoder is a remote API call.
3. **Patch upstream**: contribute a `vector_in` parameter to the upstream library and gate the router's release on the patch landing. Highest cost, lowest maintenance burden long-term.

The router logs a `single_pass_embedding_unavailable` warning at startup if the spike has not been verified for the configured library versions.

**Consequences:**

- Phase 1 cannot be considered complete until this spike runs.
- Phase 2 implementation work depends on the spike outcome.
- The integration is brittle to upstream library updates: a refactor in `semantic-router` or `routellm` could break the white-box path. Pin upstream versions (`semantic-router>=0.1.5,<0.2`, `routellm>=0.2,<0.3`) and add an integration test that catches re-encoding regressions (it can detect duplicate encoder calls by counting invocations of the `EmbeddingProvider` mock).

---

### ADR-002: Embedding Provider Is Pluggable, Not Hardcoded

**Status:** Accepted.

**Context:**

The naive design loads a local sentence-transformers model into the router process. With BGE-large at ~1.5GB and 8 Uvicorn workers, that's 12GB of RAM consumed by routing alone. For larger encoders or more workers, this becomes the dominant memory cost in the deployment.

**Decision:**

The router never instantiates an encoder directly. All embedding work flows through the `EmbeddingProvider` protocol (see [Executor Model](pipeline.md#34-executor-model-cpu-bound-work-off-the-loop)). Three implementations ship with the library:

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

Earlier drafts of this spec treated the single encoder pass inconsistently — the pipeline section described it as a fact, the open-questions section listed it as an open question. This inconsistency made the latency budget unreliable: if the encoder might fire 1, 2, or 3 times depending on integration luck, the documented latency numbers are meaningless.

**Decision:**

The single encoder pass is a **System Invariant**, enforced at three levels:

1. **Type level:** The `EmbeddingProvider` is passed by reference to all consumers (cache, intent, scorer). Each consumer accepts a pre-computed embedding parameter, never the raw text.
2. **Test level:** A unit test counts invocations of a mocked `EmbeddingProvider.encode()` and asserts exactly 1 call per request. Any code change that introduces a second call fails CI.
3. **Runtime level:** The router increments a counter in `RoutingProvenance.encoder_invocation_count`. Telemetry alerts on any value > 1. In dev mode, > 1 raises an exception.

**Fallback:**

If the white-box integration in [ADR-001](#adr-001-white-box-integration-with-upstream-routing-libraries) fails and the implementation must accept double-encoding, ADR-003 is **temporarily relaxed** but logged as a known regression. The runtime assertion is downgraded to a warning, and the latency budget in [§3.1](pipeline.md#31-latency-budget-why-parallelization-matters) is updated to reflect the regression. The team commits to restoring the invariant in a follow-up release.

**Consequences:**

- The latency budget can be trusted as a contract, not a hope.
- Performance regressions caused by accidental re-encoding are caught immediately, not in production.
- The contract is enforceable: "single-pass embedding" stops being a phrase in the docs and becomes a property the test suite proves.

---

### ADR-004: Claude Tokenization Uses `LOCAL_APPROXIMATE`, Not `LOCAL_EXACT`

**Status:** Accepted.

**Context:**

The router promises [multi-family tokenization](components.md#93-token-accounting) for every configured tokenizer family in Phase A.1, with each candidate model using its own family-correct count in the capability filter. For OpenAI families this is satisfied by `tiktoken` (`cl100k_base`, `o200k_base`); for Llama 3 by `tiktoken.load_tiktoken_bpe(...)` against a vendored `tokenizer.model`; for DeepSeek by `tokenizers.Tokenizer.from_file(...)` against a vendored `tokenizer.json`. For Anthropic Claude 3+, **no local tokenizer exists**:

- The legacy `anthropic.Anthropic().count_tokens()` was removed from the SDK and never matched Claude 3 anyway.
- The only sanctioned method for Claude 3+ is the remote `messages.count_tokens` API (network round-trip).
- Community packages (`Xenova/claude-tokenizer`, `javirandor/anthropic-tokenizer`) are either Claude 1/2 era (wrong for Claude 3+) or explicit reverse-engineered approximations the authors warn against shipping.

A `tokenizer: "claude"` declaration with `tokenizer_strategy: "local_exact"` is unbuildable. Pretending otherwise produces silent under-counting (because the legacy Claude 1/2 BPE under-counts Claude 3 by ~10-15% on typical English) and pushes routing decisions across the context window.

**Decision:**

The `claude` tokenizer family uses `tokenizer_strategy: "local_approximate"`. The implementation:

1. Computes `cl100k_base` token counts via `tiktoken` (already on the critical path for the OpenAI families).
2. Multiplies the count by `TokenAccountingConfig.approximate_scale_factor_claude` (default `1.15`, empirically derived from sampling Anthropic's `messages.count_tokens` against `cl100k_base` on English prose and code).
3. Sets `is_approximate=True` on the resulting `TokenEstimate`.
4. The capability filter applies `context_safety_margin_approximate` (default `0.80`) instead of `context_safety_margin_exact` (default `0.90`) when the estimate is approximate. The wider margin absorbs both the routine drift (special tokens, system prompt overhead) AND the wider error bars on the scale-factor approximation.

Tenants needing exact Claude counts (regulated workloads, prepaid budgets where the 5% approximation error is unacceptable) can opt into `tokenizer_strategy: "remote"` per model. The remote strategy is allowed in Phase A.1 only when its expected wall-clock is ≤ the encoder pass; otherwise the router transparently downgrades to `LOCAL_APPROXIMATE` and logs the downgrade.

**Consequences:**

- The latency budget for Phase A.1 is unaffected — `cl100k_base` counts were already computed for the OpenAI families.
- Routing decisions for Claude models are 5-15% conservative on input length, which biases against Claude in edge cases near the context window. This is the intended trade-off: under-routing to Claude when context is tight is safer than over-routing into a context overflow.
- Cost forecasting for Claude is similarly conservative. Reconciliation against `Usage.estimated_cost_usd` post-call closes the loop.
- The scale factor is calibratable: consumers can re-fit it against their own corpora and update `approximate_scale_factor_claude` in YAML.
- If Anthropic ships an official local Claude 3+ tokenizer in a future SDK release, this ADR is superseded by a follow-up that flips the strategy to `LOCAL_EXACT` and removes the safety-margin asymmetry.
