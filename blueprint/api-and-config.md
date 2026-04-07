# Public API, Configuration, and Core Types

This file defines the surface a consumer of the library actually touches: the public API methods, the YAML / Pydantic configuration schema, the core dataclasses returned by the router, and the composability story with sibling libraries (`llm-guardrails`, `llm-telemetry`, `llm-evals`). See [`pipeline.md`](pipeline.md) for the runtime architecture and [`components.md`](components.md) for per-component deep dives.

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

# --- RESOURCES (executor pool sizing) ---
resources:
  cpu_executor_workers: 8        # thread pool for tokenizers + small encoders
  process_executor_workers: 0    # opt-in process pool for heavy local encoders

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
# The router never calls a counting API on the critical path; remote count
# strategies are allowed in Phase A.1 only when faster than the encoder pass.
token_accounting:
  routing_encoder: "cl100k_base"          # tiktoken encoder for local estimation
  reasoning_headroom_ratio: 0.15
  max_output_reservation: 4096
  context_safety_margin_exact: 0.90       # filter rejects > 90% of context window for LOCAL_EXACT
  context_safety_margin_approximate: 0.80 # tighter margin for LOCAL_APPROXIMATE / REMOTE families
  approximate_scale_factor_claude: 1.15   # cl100k_base × 1.15 ≈ Claude tokenizer (empirical)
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
# Each model declares its tokenizer (required), tokenizer strategy, and structured tool capability.
# tokenizer_strategy:
#   local_exact       — tiktoken or vendored BPE; ground-truth accuracy
#   local_approximate — cl100k_base × scale factor; widened safety margin
#   remote            — provider count_tokens API (only allowed when ≤ encoder wall-clock)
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
    tokenizer_strategy: "local_approximate"   # no local Claude 3+ tokenizer exists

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
    tokenizer_strategy: "local_approximate"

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
    tokenizer_strategy: "local_approximate"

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
    tokenizer_strategy: "local_exact"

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
    tokenizer_strategy: "local_exact"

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
    tokenizer_strategy: "local_exact"     # vendored tokenizer.json (HF format)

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
    tokenizer_strategy: "local_exact"     # vendored tokenizer.model loaded via tiktoken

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
  breaker_store: "in_memory"              # in_memory | redis | hybrid
  rate_monitor_store: "in_memory"         # in_memory | redis | hybrid
  redis_url: null                         # required if either store is "redis" or "hybrid"
  hybrid_flush_interval_ms: 100           # how often to push local state to Redis (hybrid only)
  hybrid_flush_event_threshold: 50        # or after this many events, whichever comes first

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


class ResourceConfig(BaseModel):
    """
    Executor pool sizing for the ResourceManager. Tokenizers and small
    embedding models run in the CPU thread pool; larger LOCAL encoders may
    use the optional process pool. Most production deployments using larger
    encoders should use a sidecar EmbeddingProvider instead, which sidesteps
    the GIL without paying inter-process serialization cost.
    """
    cpu_executor_workers: int = 8
    process_executor_workers: int = 0     # 0 = disabled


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
    routing_encoder: str = "cl100k_base"          # used by local tiktoken estimator and as the
                                                  # base for LOCAL_APPROXIMATE strategies
    reasoning_headroom_ratio: float = 0.15
    max_output_reservation: int = 4096
    # Two safety margins: tighter for approximate estimates so the capability
    # filter doesn't accidentally pick a model where the approximation under-
    # counts and pushes the request over the context window mid-generation.
    context_safety_margin_exact: float = 0.90
    context_safety_margin_approximate: float = 0.80
    # Empirical scale factor: cl100k_base counts tend to under-count Claude
    # tokens by ~10-15% on English prose and code; 1.15 is the documented
    # default. Tenants needing tighter accuracy can opt into the REMOTE
    # strategy via per-model `tokenizer_strategy: "remote"`.
    approximate_scale_factor_claude: float = 1.15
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
    tool_capability: ToolCapability = Field(default_factory=ToolCapability)
    supports_structured_output: bool = False
    supports_prompt_caching: bool = False
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    cost_per_1k_cached_input: float = 0.0
    model_family: str = ""
    contract_class: str = "tier_3"
    tokenizer: str                        # required — refused at startup if unset
    # Examples: "cl100k_base", "o200k_base", "claude", "llama3", "deepseek"
    tokenizer_strategy: Literal["local_exact", "local_approximate", "remote"] = "local_exact"
    # local_exact       — tiktoken or vendored BPE
    # local_approximate — base encoder × scale factor; widens the capability
    #                     filter's safety margin via context_safety_margin_approximate
    # remote            — provider count_tokens API; allowed in Phase A.1
    #                     ONLY when its expected wall-clock ≤ encoder pass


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
    # Pydantic v2 deep-copies mutable defaults per instance, so a list literal
    # would also be safe at runtime. We use default_factory anyway: it's the
    # documented convention across this codebase, and it makes the
    # construction site explicit when reading the field declaration.
    levels: list[DegradationLevelConfig] = Field(
        default_factory=lambda: [
            DegradationLevelConfig(name="same_model_alt_deployment", preserves_contract=True),
            DegradationLevelConfig(name="same_family_same_contract", preserves_contract=True),
            DegradationLevelConfig(name="same_intent_rescore", preserves_contract=False),
            DegradationLevelConfig(name="emergency_fallback", preserves_contract=False),
            DegradationLevelConfig(name="fail", preserves_contract=False),
        ]
    )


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
    encoder: EmbeddingProviderConfig = Field(default_factory=EmbeddingProviderConfig)
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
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
    (cl100k_base for older OpenAI, o200k_base for GPT-4o, the Llama
    tokenizer for Llama models, vendored BPE for DeepSeek). Anthropic
    Claude has no shipped local tokenizer for Claude 3+, so the
    `claude` family uses an APPROXIMATE strategy: cl100k_base counts ×
    a documented scale factor (default 1.15). Approximate estimates
    set `is_approximate = True` and the capability filter applies a
    tighter safety margin to compensate.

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
    is_approximate: bool = False          # True for LOCAL_APPROXIMATE / REMOTE strategies


@dataclass(frozen=True)
class MultiFamilyTokenMap:
    """
    Token counts for every configured tokenizer family, computed
    concurrently in Phase A.1. Phase B looks up the count for the
    chosen pair's tokenizer family in O(1).
    """
    counts: dict[str, TokenEstimate]      # keyed by tokenizer name
    families_computed: tuple[str, ...]    # tuple of all families included (deterministic order)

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
    cached_input_tokens: int              # provider-reported cache hits; 0 for providers without caching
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
    cached_input_tokens: int              # provider-native cached tokens; ALWAYS set, never None.
                                          # Providers without prompt caching report 0.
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
    """
    Audit-grade provenance for every routing decision.

    CONSTRUCTION PATTERN. RoutingProvenance is frozen on purpose — once
    a request has been logged, the record must not change. Some fields
    (`provider_request_id`, `final_token_count` on RoutingDecision) are
    only known AFTER the LLM call returns. The router constructs the
    provenance in TWO phases:

        # Phase B — initial frozen instance, populated with everything
        # known before the call.
        prov = RoutingProvenance(
            policy_version=...,
            route_reason_codes=[...],
            ...
            provider_request_id=None,
        )

        # After the LLM call — produce a NEW frozen instance via replace.
        # No in-place mutation.
        prov = dataclasses.replace(
            prov,
            provider_request_id=response.headers.get("x-request-id"),
        )

    All "post-call" fields use `dataclasses.replace`. There is no
    `object.__setattr__` escape hatch in the router code — that would
    bypass the immutability the frozen flag exists to enforce.
    """
    policy_version: str
    route_reason_codes: list[str]         # ["intent_match", "difficulty_below_threshold", "weak_selected"]
    expansion_step: int                   # 0 = pair selected directly, 1-5 = expansion path
    expansion_reason: str | None          # "strong_over_budget" | "weak_no_vision" | ...
    degradation_level: int                # 0 = primary, 1-5 = ladder
    fallback_depth: int                   # how many fallbacks attempted
    cache_source: str | None              # "semantic" | "provider_native" | None
    routing_encoder: str                  # tokenizer family used for the selected model
    encoder_invocation_count: int         # ADR-003 invariant: must be 1; >1 is a regression
    provider_request_id: str | None       # provider's correlation ID (post-call)
    session_id: str | None                # recorded, not used for routing (yet)
    tenant_id: str | None
    failure_mode: str                     # "fail_open" | "fail_closed"
    # Streaming resume audit fields
    is_stitched: bool                     # True if response was reconstructed via stateful_resume
    stitch_count: int                     # number of resume attempts (0 if not stitched)


@dataclass(frozen=True)
class RoutingDecision:
    """
    The full record of how a single request was routed. Frozen.

    CONSTRUCTION PATTERN. Like RoutingProvenance, this dataclass is
    frozen and uses `dataclasses.replace` to fill in post-call fields.
    The router builds an initial RoutingDecision in Phase B and passes
    it to the LLM call. After the call returns, it constructs the final
    instance with:

        decision = dataclasses.replace(
            decision,
            final_token_count=FinalTokenCount(...),
            provenance=dataclasses.replace(
                decision.provenance,
                provider_request_id=request_id,
            ),
        )

    No in-place mutation. The `final_token_count: FinalTokenCount | None`
    field is None on the pre-call instance and populated on the post-call
    instance via the replace pattern above.
    """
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
    final_token_count: FinalTokenCount | None  # populated post-call via dataclasses.replace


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
