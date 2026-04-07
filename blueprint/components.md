# Component Specifications

Per-component deep dives. Each section corresponds to a stage or subsystem the router runs through. See [`pipeline.md`](pipeline.md) for how these compose into a request flow, and [`api-and-config.md`](api-and-config.md) for the type definitions referenced throughout.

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

When Stage 1 returns a hit, the router cancels the in-flight intent classification (Stage 2 in Phase A.2). This saves the intent classification cost on the *current* request — the encoder has already run in Phase A.1 — and removes the need to run the difficulty scorer in Phase B. But it also means the live request never produces a fresh `intent`, `intent_confidence`, or `difficulty_score` — and without those fields, every cache hit becomes a hole in the analytics pipeline.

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

**Per-family strategies (`TokenCountStrategy`):**

Not every model family has a clean local tokenizer. The router declares a `TokenCountStrategy` per family in `ModelConfig.tokenizer_strategy`:

```python
class TokenCountStrategy(str, Enum):
    LOCAL_EXACT = "local_exact"
    # tiktoken (cl100k_base, o200k_base) or a vendored BPE loaded via the
    # `tokenizers` library or `tiktoken.load_tiktoken_bpe`. Ground-truth
    # accuracy. Used for OpenAI, Llama 3, and DeepSeek families.

    LOCAL_APPROXIMATE = "local_approximate"
    # cl100k_base counts × an empirical scale factor (default 1.15 for the
    # `claude` family). Used when no local tokenizer exists for the family.
    # Sets `is_approximate=True` on the resulting TokenEstimate; the
    # capability filter applies a tighter safety margin.

    REMOTE = "remote"
    # Provider count_tokens API call. Allowed in Phase A.1 ONLY when its
    # expected wall-clock is ≤ the encoder pass — otherwise the router
    # transparently falls back to LOCAL_APPROXIMATE. Use for tenants that
    # need exact Claude counts and are willing to pay the per-call cost.
```

| Family | Strategy | Implementation |
|---|---|---|
| `cl100k_base` | `LOCAL_EXACT` | `tiktoken.get_encoding("cl100k_base")` |
| `o200k_base` | `LOCAL_EXACT` | `tiktoken.get_encoding("o200k_base")` |
| `llama3` | `LOCAL_EXACT` | `tiktoken.load_tiktoken_bpe(...)` from a vendored `tokenizer.model` shipped under `llm_router/tokenizers/llama3/` |
| `deepseek` | `LOCAL_EXACT` | `tokenizers.Tokenizer.from_file(...)` from a vendored `tokenizer.json` shipped under `llm_router/tokenizers/deepseek/` |
| `claude` | `LOCAL_APPROXIMATE` | `cl100k_base` count × `approximate_scale_factor_claude` (default 1.15). Anthropic does not ship a local tokenizer for Claude 3+; the only sanctioned exact path is the remote `messages.count_tokens` API, available via `REMOTE` for tenants who want it. |

**Why no local Claude tokenizer.** As of this blueprint, Anthropic has removed the legacy local `count_tokens` from the SDK and the only sanctioned method for Claude 3+ is the remote `messages.count_tokens` API. Community packages (`Xenova/claude-tokenizer`, `javirandor/anthropic-tokenizer`) are either Claude 1/2 era (wrong for Claude 3+) or explicit reverse-engineered approximations the authors warn against shipping. The router could pretend otherwise and silently produce wrong counts; instead it labels the strategy `LOCAL_APPROXIMATE` and widens the safety margin so the wrongness is bounded. See [ADR-004](decisions.md#adr-004-claude-tokenization-uses-local_approximate-not-local_exact) for the rationale.

**Tokenizer registry:**

```python
class TokenizerRegistry:
    """
    Maps tokenizer names to tokenizer instances and their strategy.
    Loaded once at startup. The registry refuses to start if a configured
    model has no known tokenizer entry — silent fallback to a wrong
    tokenizer is exactly the failure mode this whole system is trying to
    avoid.
    """

    def __init__(self, model_catalog: dict[str, ModelConfig]) -> None:
        # Discover unique (family, strategy) pairs from the model catalog.
        # The registry stores families as a tuple, not a set, so iteration
        # order is deterministic across runs and across Python versions.
        seen: dict[str, TokenCountStrategy] = {}
        for model in model_catalog.values():
            if model.tokenizer in seen and seen[model.tokenizer] != model.tokenizer_strategy:
                raise ConfigError(
                    f"Tokenizer {model.tokenizer!r} is declared with both "
                    f"{seen[model.tokenizer]} and {model.tokenizer_strategy} "
                    f"strategies across the model catalog."
                )
            seen[model.tokenizer] = model.tokenizer_strategy
        self._families: tuple[str, ...] = tuple(sorted(seen.keys()))
        self._strategies: dict[str, TokenCountStrategy] = seen
        self._tokenizers: dict[str, Tokenizer] = {
            family: load_tokenizer(family, seen[family]) for family in self._families
        }

    def families(self) -> tuple[str, ...]:
        return self._families

    def for_family(self, family: str) -> Tokenizer:
        return self._tokenizers[family]

    def is_approximate(self, family: str) -> bool:
        return self._strategies[family] != TokenCountStrategy.LOCAL_EXACT


def load_tokenizer(family: str, strategy: TokenCountStrategy) -> Tokenizer:
    """
    Loads the tokenizer for the given family. The lookup is hardcoded
    against the families the library ships with; vendor-specific families
    must register through a future `register_tokenizer(name, loader)`
    extension point.
    """
    if family in ("cl100k_base", "o200k_base"):
        return TiktokenWrapper(tiktoken.get_encoding(family))
    if family == "llama3":
        # Llama 3 tokenizer file vendored under llm_router/tokenizers/llama3/
        return TiktokenBPEWrapper(
            tiktoken.load_tiktoken_bpe(_resource_path("llama3/tokenizer.model"))
        )
    if family == "deepseek":
        # DeepSeek HF-format tokenizer.json vendored under llm_router/tokenizers/deepseek/
        from tokenizers import Tokenizer  # noqa: F811 — namespace clash, see __init__.py
        return HFTokenizerWrapper(Tokenizer.from_file(_resource_path("deepseek/tokenizer.json")))
    if family == "claude":
        # No local Claude 3+ tokenizer exists. LOCAL_APPROXIMATE wraps
        # cl100k_base with a documented scale factor.
        return ApproximateTokenizer(
            base=TiktokenWrapper(tiktoken.get_encoding("cl100k_base")),
            scale_factor=1.15,  # overridable via TokenAccountingConfig
            family=family,
        )
    raise ConfigError(f"Unknown tokenizer family: {family!r}")
```

The registry is built from the model catalog at router initialization. Each `ModelConfig` declares its `tokenizer` field (e.g., `o200k_base`, `claude`, `llama3`) AND its `tokenizer_strategy`. The router refuses to start if a configured model has no known tokenizer.

**Why not call the provider's counting API on the critical path?** OpenAI does not offer a token counting endpoint that is faster than a local tokenizer. Anthropic's `messages.count_tokens` is a remote call (~30-100ms). Calling it just to count tokens before calling the LLM API doubles latency for no benefit when the result is only used for the routing decision. The router's rule is therefore: **the router never calls a counting API on the critical path.** A `REMOTE` strategy MAY run concurrently in Phase A.1 only when its expected wall-clock is ≤ the encoder pass; otherwise the router falls back to `LOCAL_APPROXIMATE` automatically and logs the downgrade.

**Definitive count (`FinalTokenCount` and `Usage`):**

Comes from the provider's response payload after the LLM call completes. Used for cost attribution, billing, telemetry, and the per-tenant budget ledger. This is the only number that ever appears in invoices or accounting. Includes provider-native cache hits (`cached_input_tokens`), which routing-time estimates cannot know about. Providers without prompt caching report `0`.

**Capability filter integration:**

The capability filter calls `token_map.for_model(candidate)` for each candidate model and uses the resulting estimate against `candidate.context_window`, with a configurable safety margin. Two margins exist:

- `context_safety_margin_exact` (default 0.90) — applied when the estimate's `is_approximate` flag is `False`. The 10% headroom protects against minor drift (special tokens, system prompt overhead).
- `context_safety_margin_approximate` (default 0.80) — applied when `is_approximate` is `True`. The 20% headroom absorbs both the minor drift AND the wider error bars on the scale-factor approximation.

```python
def effective_margin(estimate: TokenEstimate, cfg: TokenAccountingConfig) -> float:
    return (
        cfg.context_safety_margin_approximate
        if estimate.is_approximate
        else cfg.context_safety_margin_exact
    )
```

Cost forecasting against the budget uses `token_map.for_model(candidate) × candidate.cost_per_1k_input` for the routing decision, then reconciles against `Usage.estimated_cost_usd` post-call. If the post-call cost exceeds the budget by more than the safety margin, the discrepancy is logged for telemetry and (depending on tenant `budget_enforcement` mode) may trigger hard rejection of the response. Approximate-strategy estimates use the same widened margin for cost forecasting that they use for context fitting.

---

### 9.4 Capability Filter

The capability filter eliminates models that physically cannot handle the request. It runs in Phase B, after the looked-up token estimate is available and the policy decision is in hand.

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
         <= model.context_window * effective_margin(token_map.for_model(model), token_cfg))
    and (model.provider in policy.eligible_providers)
    and (model.name not in tenant_policy.denied_models)
    and (estimated_cost(model, token_map.for_model(model)) <= policy.max_budget_usd)
]
```

A request that asks for parallel tool calls against an Ollama model with `format: "prompt_injected"` is filtered out, even if `tools` is loosely supported. Better to fall back to a more capable model than to discover the limitation at runtime. When the filter eliminates both members of the intent's pair, the router enters [Candidate Set Expansion](#95b-candidate-set-expansion-when-the-intent-pair-is-eliminated) before falling through to Phase B's later stages.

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

**fail_closed interaction (sharper than the v1 spec):**

`fail_closed` requests can produce silent contract drift if expansion crosses a model family or contract class. The previous spec said "expansion is restricted to steps 1-2," but step 1 in the example catalog already crosses providers (`anthropic/claude-sonnet → openai/gpt-4o`). That contradicted the cross-family lock used by `stateful_resume` in [§9.8](#98-provider-adapters).

The tightened rule:

- **Step 1 (intent's fallback pair) is allowed for `fail_closed` ONLY IF** `fallback.model_family == primary.model_family` AND `fallback.contract_class == primary.contract_class`. Otherwise, step 1 is skipped.
- **Step 2 (same `model_family` across all intents)** is allowed for `fail_closed` unconditionally — by construction it preserves the family, and the contract-class filter inside the step keeps it within the requested tier.
- **Steps 3–5** cross intent or contract boundaries and remain forbidden for `fail_closed`. The request is rejected with `NoEligibleModelError` and the reason chain attached.

Callers that need the v1 looser behavior (cross-family fallback under `fail_closed`) can opt in per-request with `requirements={"allow_cross_family_fallback": True}`. The override is recorded in `RoutingProvenance.route_reason_codes` as `"fail_closed_cross_family_override"` so audits can find it.

This matches the cross-family lock in [§9.8](#98-provider-adapters) for `stateful_resume` — both features now use the same family/contract boundary.

---

### 9.6 Difficulty Scorer (Stage 3)

Same as v1. No changes.

---

### 9.7 Availability Guard + Degradation Ladder (Stage 4)

**Circuit breaker:** State machine same as v1 (closed → open → half-open → closed). Failures that trigger: connection timeouts, HTTP 500/502/503/504. HTTP 429 is handled by the rate monitor, not the breaker.

**Distributed state (the multi-worker problem):**

A naive in-process breaker is wrong for any deployment with more than one process. If one Uvicorn worker trips its breaker because OpenAI is down, the other 7 workers keep hammering the dead endpoint until they each fail independently. That is a thundering herd, and it makes the breaker counterproductive.

The library exposes a `BreakerStateStore` protocol with three implementations:

```python
class BreakerStateStore(Protocol):
    async def start(self) -> None: ...
    """
    Lifecycle hook: launches any background tasks the store needs.
    InMemory and pure-Redis stores are no-ops here. HybridBreakerStore
    starts its Pub/Sub listener inside this method. Called by
    ResourceManager.start() before the router serves any request.
    """

    async def stop(self) -> None: ...
    """Cancel background tasks. Called by ResourceManager.shutdown()."""

    async def get_state(self, provider: str) -> BreakerState: ...
    async def record_failure(self, provider: str) -> int: ...        # returns new failure count
    async def record_success(self, provider: str) -> None: ...

    async def trip(self, provider: str, recovery_at: float) -> bool: ...
    """
    Attempt to flip the breaker from CLOSED to OPEN. Returns True if THIS
    caller won the trip race (and is responsible for any side effects like
    publishing the state change), False if another caller already tripped
    it within the cool-down window. The InMemory implementation always
    returns True (single-process, no race).
    """

    async def try_half_open(self, provider: str) -> bool: ...        # atomic CAS

@dataclass
class BreakerState:
    status: Literal["closed", "open", "half_open"]
    failure_count: int
    opened_at: float | None
    recovery_at: float | None
```

- **`InMemoryBreakerStore`** (default) — single-process state. Acceptable for single-worker deployments, local development, and CLI tools. `start()` and `stop()` are no-ops.
- **`RedisBreakerStore`** (optional) — uses `INCR` for atomic failure counters and `SET NX EX` for atomic state transitions. All workers in the fleet observe the same breaker state. `start()` and `stop()` are no-ops because every read is a Redis call.
- **`HybridBreakerStore`** (recommended for production) — combines local in-memory state with asynchronous Redis sync. The hot path (checking whether the breaker is open) reads from local memory at O(1) — no network round-trip. State changes are written through to Redis and propagated to other workers via Redis Pub/Sub. The local copy is updated when Pub/Sub messages arrive.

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
        self._stopping = asyncio.Event()

    async def start(self) -> None:
        # Launch the pub/sub listener so other workers' state changes
        # propagate into self._local. Without this call, the hybrid model
        # silently degrades to pure-local — every worker only knows about
        # its own trips. The ResourceManager wires this up at startup.
        self._pubsub_task = asyncio.create_task(self._pubsub_loop())

    async def stop(self) -> None:
        self._stopping.set()
        if self._pubsub_task is not None:
            self._pubsub_task.cancel()
            try:
                await self._pubsub_task
            except asyncio.CancelledError:
                pass

    async def get_state(self, provider: str) -> BreakerState:
        # Hot path — no I/O.
        return self._local.get(provider, BreakerState(status="closed", failure_count=0,
                                                       opened_at=None, recovery_at=None))

    async def trip(self, provider: str, recovery_at: float) -> bool:
        # Single-winner CAS in Redis (same as RedisBreakerStore).
        # The 5s cool-down debounces concurrent trip attempts; it is
        # INDEPENDENT of the breaker `recovery_timeout` (typically 30s+),
        # which controls how long the breaker stays OPEN before going
        # HALF_OPEN.
        won = await self._redis.set(
            f"breaker:{provider}:tripped",
            str(recovery_at),
            nx=True,
            ex=5,
        )
        if won:
            new_state = BreakerState(
                status="open",
                failure_count=0,
                opened_at=time.time(),
                recovery_at=recovery_at,
            )
            self._local[provider] = new_state
            await self._redis.hset(
                f"breaker:{provider}:state",
                mapping={
                    "status": "open",
                    "opened_at": new_state.opened_at,
                    "recovery_at": recovery_at,
                },
            )
            # Notify other workers — they update their local copy on receipt.
            await self._redis.publish(
                "breaker:events",
                json.dumps({
                    "provider": provider,
                    "state": "open",
                    "recovery_at": recovery_at,
                }),
            )
        else:
            # We LOST the trip race — another worker already tripped within
            # the cool-down window. Don't wait for Pub/Sub to catch us up:
            # we already observed a failure that triggered THIS trip attempt,
            # so we know the breaker should be OPEN locally right now. Read
            # the canonical state from Redis and apply it immediately.
            raw = await self._redis.hgetall(f"breaker:{provider}:state")
            if raw:
                self._local[provider] = BreakerState(
                    status=raw.get(b"status", b"open").decode(),
                    failure_count=0,
                    opened_at=float(raw.get(b"opened_at", b"0") or 0) or None,
                    recovery_at=float(raw.get(b"recovery_at", b"0") or 0) or None,
                )
        return bool(won)

    async def _pubsub_loop(self) -> None:
        """Background task: listens for state changes from other workers."""
        pubsub = self._redis.pubsub()
        await pubsub.subscribe("breaker:events")
        try:
            async for message in pubsub.listen():
                if self._stopping.is_set():
                    break
                if message["type"] != "message":
                    continue
                event = json.loads(message["data"])
                self._local[event["provider"]] = BreakerState(
                    status=event["state"],
                    failure_count=0,
                    opened_at=time.time(),
                    recovery_at=event.get("recovery_at"),
                )
        finally:
            await pubsub.unsubscribe("breaker:events")
```

**Convergence guarantees:**

The hybrid model is eventually consistent. There is a brief window (typically <100ms) between a worker tripping the breaker and the *other* workers' local copies being updated via Pub/Sub. During that window, those other workers may still hit the failing provider. This is acceptable for breakers because:

1. The window is short relative to typical recovery timeouts (30s+).
2. Each worker's local breaker also trips on its own failures, so the slow propagation doesn't prevent local protection.
3. The losing-race fix above ensures that a worker which observed the failure (but lost the CAS) updates its own local state immediately from Redis without waiting for Pub/Sub.
4. Strict consistency would require synchronous Redis reads on every request, which costs more latency than it saves.

The same hybrid pattern applies to the rate monitor: local sliding-window counters with periodic flush to Redis (default: every 100ms or every 50 events, whichever comes first).

**The trip-time herd problem:**

If 10 workers detect a provider failure in the same millisecond, a naive implementation would have all 10 workers attempt to flip the breaker from CLOSED to OPEN simultaneously. Even if the flips are individually atomic, this can cause the breaker to flap (close → open → close → open) as workers race against each other and the recovery timer.

The fix is the single-winner CAS in `trip()` shown above: `SET NX EX <cool_down_seconds>` on a "tripped" sentinel key. Only the first worker to set the key wins and broadcasts the state change. The other 9 workers see "already tripped" — and now also pull the canonical state from Redis on the same code path so they don't keep hammering the dead provider.

The same single-winner pattern applies to the half-open probe: only one worker is allowed to make the probe call at a time. The probe key has a short TTL, so if the probing worker dies mid-probe, another worker can take over after the TTL expires.

The same protocol pattern applies to the rate monitor (`RateMonitorStore` with in-memory and Redis implementations). The Redis implementation uses sliding-window counters via `ZADD` + `ZREMRANGEBYSCORE`.

**Configuration:**

```yaml
availability:
  breaker_store: "in_memory"        # in_memory | redis | hybrid
  rate_monitor_store: "in_memory"   # in_memory | redis | hybrid
  redis_url: null                   # required if either is "redis" or "hybrid"
  hybrid_flush_interval_ms: 100
  hybrid_flush_event_threshold: 50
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
    def supports_assistant_prefill(self) -> bool: ...
```

**AnthropicAdapter:** cache_control injection, tool schema translation, stop_reason mapping, cached token extraction. `supports_assistant_prefill() → True`.

**OpenAIAdapter:** long-prefix ordering for automatic caching, json_schema structured output, streaming usage inclusion. `supports_assistant_prefill() → False` (Chat Completions does not support prefill).

**OllamaAdapter:** /api/chat format translation, limited tool support. `supports_assistant_prefill() → False`.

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
  - **The originating provider supports native assistant prefill** (`adapter.supports_assistant_prefill() → True`). Anthropic supports this directly: a `messages` array can end with an assistant role and the model continues from there. Standard OpenAI Chat Completions does **not** support assistant prefill — sending an assistant message as the last entry causes the model to start a new response rather than continue the existing one. For OpenAI sources, `stateful_resume` is not available; the router transparently downgrades to `fail_fast`.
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

Every `CompletionResult` includes a `RoutingProvenance` record. The canonical definition lives in [`api-and-config.md` §8](api-and-config.md#8-core-types) and is shared across the whole pipeline — there is no second declaration. The fields cover policy version, route reason codes, expansion step, expansion reason, degradation level, fallback depth, cache source, the routing encoder used, the encoder invocation count (the [ADR-003](decisions.md#adr-003-single-pass-embedding-is-a-system-invariant) audit field), provider request ID, session ID, tenant ID, failure mode, and the stateful-resume flags (`is_stitched` / `stitch_count`).

This enables finance, security, and SRE to answer "why was this call sent to this target?" from the routing trace alone. Because `RoutingProvenance` is frozen, the post-call fields (`provider_request_id` and any future fields populated after the LLM call returns) are filled in via `dataclasses.replace(...)` rather than in-place mutation — see the construction-pattern docstring on the type definition.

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

The middleware chain wraps the LLM call with cross-cutting concerns. Order matters and is fixed:

```
timeout → shadow → retry → call
```

Read outermost-to-innermost: `timeout` wraps everything; `shadow` wraps retry; `retry` wraps the actual provider call. Concretely the chain is built `timeout(shadow(retry(call)))`, so when `shadow.__call__` invokes `await next(request)`, it sees the *final* result for the request — after all retry attempts have completed.

**Why shadow is OUTSIDE retry, not inside:** an earlier draft of this spec ordered the chain `timeout → retry → shadow → call`, which placed shadow inside retry. With that ordering, every retried attempt fires its own shadow request, multiplying shadow cost by the retry count and corrupting the "primary vs shadow" comparison telemetry the feature exists to produce. The corrected ordering above guarantees one shadow per request.

`retry_partial_streams` is the only retry knob that meaningfully changes shadow behavior — it does not, because shadow is observational only and never participates in the retry loop. See [`api-and-config.md` §7.2](api-and-config.md#72-pydantic-models) for the full `MiddlewareConfig` schema.
