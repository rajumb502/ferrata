# FERRATA
## Core Data Models

Version 0.2 · March 2026 · DRAFT
Document 1 of 3 — Core Data Models

---

> This document is the single source of truth for every data shape in Ferrata.
> Any developer writing a plugin, backend implementation, test, or SDK reads this
> document to know exactly what fields exist, what types they are, what the constraints
> are, and what the invariants are.
>
> Document 2 (Plugin Specifications) describes how these shapes are used.
> Document 3 (Infrastructure & Integration) describes deployment patterns.
>
> Shapes are listed in dependency order — shapes that reference other shapes
> are defined after their dependencies.

---

## Conventions Used in This Document

**Type notation:**
- `str`, `int`, `float`, `bool` — Python primitives
- `X | None` — optional field, may be None
- `list[X]` — list of X
- `dict[K, V]` — dictionary with key type K and value type V
- `dict` — untyped dictionary (structure varies)

**Field annotations:**
- ✅ **Required** — must be present, never None
- ? **Optional** — may be None or omitted
- 🔒 **Immutable** — set once, never modified after initial assignment
- 📎 **Once-set** — set by exactly one plugin, never modified by any other plugin
- 🔁 **Append-only** — items may be added but never removed or modified

**The ?? operator:**
Used throughout to express priority resolution:
```
effective_value = per_request_value ?? per_tool_value ?? gateway_default ?? None
```
Means: use the first non-None value in priority order.

---

## Framework-wide Conventions

### C-1: Three-Level Resolution with None Propagation

Several gateway behaviours are configurable at three levels. The same resolution
pattern applies consistently across all of them:

```
Level 1 — per-request (highest priority, caller-supplied via RequestOptions)
Level 2 — per-tool (declared in ToolDefinition or tool decorator)
Level 3 — gateway default (configured on plugin at gateway initialisation)
Level 4 — None (no enforcement — explicit absence, not a default)
```

Applies to: `timeout`, `max_input_size_kb`, `max_output_size_kb`.

When the effective value is `None` at all levels, the behaviour governed by that
setting is disabled entirely. This is a conscious choice — Ferrata logs a startup
WARNING when a gateway-level default is `None` to ensure the absence is intentional.

### C-2: Immutability of Identity Fields

Once `TenantIsolation` sets the identity fields on `CallContext`, they are immutable
for the lifetime of the pipeline execution. No plugin may modify `tenant_id`,
`user_id`, or `request_id` after TenantIsolation has set them.

### C-3: Once-Set Pipeline Fields

Certain `CallContext` fields are written by exactly one plugin and never modified
by any other. These are marked 📎 Once-set. Writing to a once-set field that is
already populated is a programming error and will throw `PipelineStateError` in
debug mode.

### C-4: retry_after is Always in Seconds

`FunctionResult.retry_after` is always an integer number of seconds. Tool authors
are responsible for normalising from whatever format their downstream API uses
(milliseconds, Unix timestamp, header vs response body) before populating this field.

### C-5: Redaction Before Emission

`AuditLogger` guarantees that `RedactionPolicy.redact()` runs before any audit
record reaches an external system — WAL write or OTel emit. There is no code path
in Ferrata where an unredacted audit record is written externally. This guarantee
is unconditional.

---

## Section 1: Gateway-Level Shapes

These shapes are created by the gateway before the pipeline executes. They are
the inputs to the pipeline.

---

### 1.1 ToolCall

The LLM's tool call in Ferrata's canonical internal format. Ferrata adopts the
LangChain canonical format as its internal representation — LangChain and LiteLLM
users pass this directly. Direct SDK users normalise before calling Ferrata.

```python
@dataclass(frozen=True)
class ToolCall:
    name:   str    # ✅ 🔒 function name exactly as registered in tool registry
    args:   dict   # ✅ 🔒 arguments as parsed by the LLM — unvalidated at this point
    id:     str    # ✅ 🔒 LLM-assigned unique call ID for this invocation
```

**Invariants:**
- `name` must not be empty string
- `args` may be an empty dict — valid for zero-argument tools
- `id` must not be empty string — used to correlate tool result with tool call in LLM conversation
- `ToolCall` is frozen — no field may be modified after construction

---

### 1.2 RequestOptions

Per-request overrides supplied by the caller. All fields are optional — absent fields
fall through to per-tool or gateway defaults per Convention C-1.

```python
@dataclass
class RequestOptions:
    timeout:            float | None = None   # ? seconds — overrides per-tool and gateway default
    max_tools:          int | None   = None   # ? SemanticRouter top-K cap override
    min_similarity:     float | None = None   # ? SemanticRouter similarity floor override
    always_include_top: int | None   = None   # ? SemanticRouter safety net override
    top_p:              float | None = None   # ? SemanticRouter nucleus selection override
    coerce:             bool | None  = None   # ? SchemaValidator coercion toggle override
    strict_output:      bool | None  = None   # ? SchemaValidator output validation override
    skip_policy:        bool         = False  # ? ExecutionSandbox policy bypass — admin only
    routing_context:    str | None   = None   # ? Short intent statement for SemanticRouter
                                              #    (~200 chars max, 1-2 sentences)
                                              #    If absent: SemanticRouter uses message
```

**Constraints:**
- `timeout` must be > 0.0 if set
- `max_tools` must be >= 1 if set
- `min_similarity` must satisfy `0.0 <= min_similarity <= 1.0` if set
- `top_p` must satisfy `0.0 < top_p <= 1.0` if set (cannot be 0.0 — a nucleus of zero probability selects no tools)
- `always_include_top` must be >= 0 if set
- `skip_policy=True` should only be used for internal or admin calls — AuditLogger
  records this flag unconditionally

---

### 1.3 TenantIdentity

Carries the identity context for a request. Constructed by the gateway from
the incoming request before the pipeline starts.

```python
@dataclass(frozen=True)
class TenantIdentity:
    tenant_id:  str        # ✅ 🔒 tenant identifier
    user_id:    str | None # ? 🔒 user identifier within the tenant — optional
    request_id: str        # ✅ 🔒 unique request identifier — auto-generated if not supplied
```

**Invariants:**
- `tenant_id` must not be empty string
- `request_id` must not be empty string
- Both fields are frozen — immutable for the lifetime of the request (Convention C-2)
- `request_id` format: UUID4 string if auto-generated. Caller-supplied IDs accepted
  as-is but must be unique per request.

---

## Section 2: ToolDefinition

Represents a single registered tool. Constructed at registration time and stored
in the Tool Registry. Read-only at pipeline execution time.

```python
@dataclass(frozen=True)
class ToolDefinition:
    # Identity
    tool_id:                str              # ✅ 🔒 unique tool identifier (registry-assigned UUID)
    name:                   str              # ✅ 🔒 function name — must be unique within tenant scope
    version:                int              # ✅ 🔒 monotonically increasing version number
    checksum:               str              # ✅ 🔒 sha256 of name+description+tags
                                            #        dual purpose: tamper detection + embedding staleness

    # Semantic content — these fields drive embedding
    description:            str              # ✅ 🔒 natural language description — what this tool does
    tags:                   list[str]        # ✅ 🔒 semantic tags — included in embedding input

    # Schema
    input_schema:           dict             # ✅ 🔒 JSON Schema for input arguments
    output_schema:          dict | None      # ? 🔒 JSON Schema for output — optional

    # Ownership
    owner:                  str              # ✅ 🔒 team or system that owns this tool
    tenant_ids:             list[str]        # ✅ 🔒 tenants permitted to use this tool
                                            #        empty list = no tenants have access

    # Execution configuration
    timeout_override:       float | None     # ? per-tool timeout in seconds (Convention C-1)
    max_input_size_kb:      float | None     # ? per-tool input size limit (Convention C-1)
    max_output_size_kb:     float | None     # ? per-tool output size limit (Convention C-1)
    downstream_rate_limit:  RateLimit | None # ? known downstream API rate limit
                                            #        ExecutionSandbox auto-creates proactive policy

    # Lifecycle
    is_active:              bool             # ✅ inactive tools are excluded from all tenant tool sets
    created_at:             datetime         # ✅ 🔒
    updated_at:             datetime         # ✅ updated on any field change
```

**Invariants:**
- `name` must match pattern `^[a-z][a-z0-9_]*$` — lowercase, underscores, no spaces
- `description` must not be empty — it is the primary input to the embedding
- `version` starts at 1 and increments by 1 on every update
- `checksum` is computed from `name + description + str(sorted(tags))` — excludes
  all administrative fields. Checksum change triggers re-embedding.
- `is_active=False` tools are excluded from `TenantToolRepository.get_tools_for_tenant()`
  results — they are never visible to the pipeline

---

### 2.1 RateLimit

Declares a known downstream API rate limit on a tool. Used by ExecutionSandbox
to create a proactive rate limit policy automatically.

```python
@dataclass(frozen=True)
class RateLimit:
    calls:          int    # ✅ maximum calls permitted
    window_seconds: int    # ✅ per this window in seconds
```

---

## Section 3: CallContext

The pipeline's shared mutable state. Passed through every plugin in order.
Each plugin reads from it and may write to its designated fields.

`CallContext` is the most important shape in Ferrata — understanding its field
ownership is essential to understanding the pipeline.

```python
@dataclass
class CallContext:

    # ─── Identity (set by gateway, immutable) ──────────────────────────────
    tenant_id:          str              # ✅ 🔒 from TenantIdentity
    user_id:            str | None       # ? 🔒 from TenantIdentity
    request_id:         str              # ✅ 🔒 from TenantIdentity
    message:            str              # ✅ 🔒 raw user message — for audit and LLM conversation
    tool_call:          ToolCall         # ✅ 🔒 the LLM's tool call
    options:            RequestOptions   # ✅ 🔒 per-request overrides — read-only after construction

    # ─── Routing context (set by gateway from RequestOptions) ───────────────
    routing_context:    str | None       # ? 🔒 short intent statement (~200 chars)
                                        #        SemanticRouter embeds this if present,
                                        #        falls back to message if absent

    # ─── TenantIsolation outputs ────────────────────────────────────────────
    all_tenant_tools:   list[ToolDefinition]  # 📎 🔒 complete scoped tool set for this tenant
                                              #        set once by TenantIsolation, never modified

    # ─── SemanticRouter outputs ─────────────────────────────────────────────
    selected_tools:     list[RankedTool]      # 📎 🔒 ranked subset of all_tenant_tools
                                              #        set once by SemanticRouter, never modified

    # ─── SchemaValidator outputs ────────────────────────────────────────────
    raw_arguments:      dict             # 📎 deep copy of tool_call.args before any coercion
                                        #        never modified after SchemaValidator sets it
    coerced_arguments:  dict             # 📎 arguments after type coercion and sanitization
                                        #        identical to raw_arguments if no coercion needed
    validation_errors:  list[str]        # 📎 empty list if validation passed
                                        #        populated if SchemaValidator rejected the call

    # ─── ExecutionSandbox outputs ───────────────────────────────────────────
    execution_context:  ExecutionContext  # 📎 timeout, permission result, policy result

    # ─── Pipeline decision log (append-only) ────────────────────────────────
    plugin_decisions:   list[PluginDecision]  # 🔁 one record appended per plugin per hook
                                              #    order reflects pipeline execution order

    # ─── Internal — not for external consumers ──────────────────────────────
    _wal_id:            str | None       # AuditLogger internal — WAL entry ID
                                        #   not part of public CallContext contract
    _started_at:        datetime         # gateway sets at pipeline start — for latency calculation
```

**Field ownership table:**

| Field | Set By | May Be Modified By |
|---|---|---|
| `tenant_id` | Gateway | Nobody — immutable |
| `user_id` | Gateway | Nobody — immutable |
| `request_id` | Gateway | Nobody — immutable |
| `message` | Gateway | Nobody — immutable |
| `tool_call` | Gateway | Nobody — immutable |
| `options` | Gateway | Nobody — immutable |
| `routing_context` | Gateway | Nobody — immutable |
| `all_tenant_tools` | TenantIsolation | Nobody — once-set |
| `selected_tools` | SemanticRouter | Nobody — once-set |
| `raw_arguments` | SchemaValidator | Nobody — once-set |
| `coerced_arguments` | SchemaValidator | Nobody — once-set |
| `validation_errors` | SchemaValidator | Nobody — once-set |
| `execution_context` | ExecutionSandbox | Nobody — once-set |
| `plugin_decisions` | All plugins | All plugins — append only |

**Invariants:**
- `plugin_decisions` is append-only — no plugin may remove or modify an existing record
- `raw_arguments` is a deep copy — it must never share object references with
  `tool_call.args` or `coerced_arguments`
- `all_tenant_tools` is set before `selected_tools` — pipeline order enforces this
- Writing to a 🔒 or 📎 field that is already set throws `PipelineStateError` in debug mode

---

## Section 4: CallResult

The gateway's response to the caller after the pipeline completes. Constructed
by the gateway and progressively populated by after_call plugins.

```python
@dataclass
class CallResult:

    # ─── Identity ───────────────────────────────────────────────────────────
    request_id:         str              # ✅ 🔒 mirrors CallContext.request_id

    # ─── SchemaValidator outputs ────────────────────────────────────────────
    raw_result:         dict | str | list | ToolResult | None
                                         # 📎 raw return value from tool function
                                         #    None if tool was blocked before execution
    normalised_result:  str | None       # 📎 serialised, size-limited result string
                                         #    None if tool was blocked before execution
    was_truncated:      bool             # 📎 True if result exceeded max_output_size_kb

    # ─── RetryManager outputs ───────────────────────────────────────────────
    final_result:       FunctionResult   # 📎 outcome after all retry attempts
    retry_count:        int              # 📎 total retries. 0 = succeeded on first attempt
    escalated:          bool             # 📎 True if EscalationHandler was called

    # ─── Convenience ────────────────────────────────────────────────────────
    succeeded:          bool             # True if final_result.status == SUCCESS
                                         # computed property — not stored
```

**Invariants:**
- `normalised_result` is always a string when populated — never a dict or list
- `retry_count` is always >= 0
- `was_truncated=True` implies `normalised_result` ends with a truncation notice
- `escalated=True` does not mean the call failed — escalation is a side effect,
  not a result classification. Check `final_result.status` for outcome.

---

## Section 5: FunctionResult

The classified outcome of a single tool execution attempt. Produced by
ExecutionSandbox (for blocks and timeouts) or by the tool execution wrapper
(for completions). RetryManager reads this to decide whether to retry.

```python
@dataclass(frozen=True)
class FunctionResult:
    status:             FunctionResultStatus  # ✅ 🔒 classified outcome
    http_status_code:   int | None            # ? 🔒 HTTP status from downstream, if applicable
    retry_after:        int | None            # ? 🔒 seconds until retry permitted
                                             #        always in seconds (Convention C-4)
                                             #        tool author normalises from downstream format
    error_message:      str | None            # ? 🔒 human readable error detail — for logging
    raw_result:         dict | str | list | ToolResult | None
                                             # ? 🔒 tool return value — None on failure
    latency_ms:         float                 # ✅ 🔒 tool execution time in milliseconds
                                             #        excludes Ferrata overhead
                                             #        includes all retry delays if RetryManager
                                             #        re-executes
```

**Invariants:**
- `retry_after` is always a positive integer if set — never zero, never negative
- `latency_ms` is always >= 0.0
- `raw_result` is None for all non-SUCCESS statuses except where the tool returned
  a result and then the downstream signalled an error (rare — document if encountered)
- `FunctionResult` is frozen — constructed once per attempt, never modified

---

### 5.1 FunctionResultStatus

```python
class FunctionResultStatus(Enum):
    # ─── Success ────────────────────────────────────────────────────────────
    SUCCESS             = "SUCCESS"
    # Tool returned normally. raw_result is populated.

    # ─── Validation ─────────────────────────────────────────────────────────
    VALIDATION_ERROR    = "VALIDATION_ERROR"
    # SchemaValidator rejected arguments. Structured error returned to LLM.
    # Self-correction candidate — RetryPolicy consulted.

    # ─── Timeouts ───────────────────────────────────────────────────────────
    TIMEOUT_FERRATA     = "TIMEOUT_FERRATA"
    # Ferrata's asyncio.wait_for() fired. Tool may still be running downstream.
    # Retry with caution — possible duplicate execution.

    TIMEOUT_DOWNSTREAM  = "TIMEOUT_DOWNSTREAM"
    # Downstream returned HTTP 408 or 504. Tool acknowledged failure.
    # Safer to retry after delay.

    # ─── HTTP errors ────────────────────────────────────────────────────────
    HTTP_5XX            = "HTTP_5XX"
    # Downstream server error (5xx excluding 504). Possibly transient.
    # RetryPolicy consulted.

    HTTP_429            = "HTTP_429"
    # Downstream rate limit. retry_after populated if Retry-After header present.
    # RetryPolicy consulted — respect_retry_after recommended.

    HTTP_4XX            = "HTTP_4XX"
    # Downstream client error (4xx excluding 429). Permanent.
    # Hard rule: never retry. Always escalate.

    # ─── Infrastructure ─────────────────────────────────────────────────────
    CONNECTION_ERROR    = "CONNECTION_ERROR"
    # Connection dropped, DNS failure, TLS error etc.
    # Hard rule: never retry. Always escalate.

    # ─── Governance blocks ──────────────────────────────────────────────────
    PERMISSION_DENIED   = "PERMISSION_DENIED"
    # ExecutionSandbox — PermissionChecker returned allowed=False.
    # Hard rule: never retry. Always escalate. Reason logged internally only.

    POLICY_BLOCKED      = "POLICY_BLOCKED"
    # ExecutionSandbox — ExecutionPolicy blocked (rate limit or time window).
    # Hard rule: never retry. Always escalate.

    # ─── Tool errors ────────────────────────────────────────────────────────
    TOOL_ERROR          = "TOOL_ERROR"
    # Tool function threw an unhandled Python exception.
    # Hard rule: never retry. Always escalate. Full traceback logged.
```

**Hard rules — RetryPolicy is never consulted for these statuses:**
```
HTTP_4XX, CONNECTION_ERROR, PERMISSION_DENIED, POLICY_BLOCKED, TOOL_ERROR
```

---

## Section 6: PluginDecision

A structured record of what one plugin decided during one hook execution.
Appended to `CallContext.plugin_decisions` by every plugin after every hook.

```python
@dataclass(frozen=True)
class PluginDecision:
    plugin_name:    str       # ✅ 🔒 e.g. "TenantIsolation", "ExecutionSandbox.Permission"
    action:         str       # ✅ 🔒 plugin-specific action value (see per-plugin tables)
    detail:         str       # ✅ 🔒 human-readable explanation of the decision
    timestamp:      datetime  # ✅ 🔒 UTC timestamp when decision was made
    latency_ms:     float     # ✅ 🔒 time taken by this plugin hook in milliseconds
```

**`action` values by plugin:**

| Plugin | Actions |
|---|---|
| TenantIsolation | `SCOPED`, `REJECTED` |
| SemanticRouter | `SELECTED`, `EMPTY`, `FAILED` |
| SchemaValidator (input) | `VALIDATED`, `REJECTED` |
| SchemaValidator (output) | `OUTPUT_VALIDATED`, `OUTPUT_TRUNCATED` |
| ExecutionSandbox.Sanitization | `ALLOWED`, `BLOCKED` |
| ExecutionSandbox.Permission | `ALLOWED`, `DENIED` |
| ExecutionSandbox.Policy | `ALLOWED`, `BLOCKED`, `POLICY_SKIPPED` |
| ExecutionSandbox.Timeout | `ALLOWED` |
| RetryManager | `PASSED_THROUGH`, `RETRYING`, `ESCALATED` |
| UsageTracker | `EMITTED` |
| AuditLogger | `EMITTED` |

**Invariants:**
- `latency_ms` >= 0.0
- `timestamp` is always UTC
- `plugin_decisions` in `CallContext` reflects pipeline execution order —
  TenantIsolation's record is always first, AuditLogger's is always last

---

## Section 7: SemanticRouter Shapes

---

### 7.1 RankedTool

A tool definition enriched with its similarity score from SemanticRouter.
Replaces raw `ToolDefinition` in the pipeline after SemanticRouter runs.

```python
@dataclass(frozen=True)
class RankedTool:
    tool:               ToolDefinition  # ✅ 🔒 the full tool definition
    similarity_score:   float           # ✅ 🔒 cosine similarity to routing query, 0.0–1.0
    rank:               int             # ✅ 🔒 1-based. 1 = most similar
```

**Invariants:**
- `similarity_score` is in [0.0, 1.0] for standard text embedding models
- `rank` is unique within a `selected_tools` list — no two tools share a rank
- `selected_tools` is ordered by ascending `rank` (rank 1 first)

---

### 7.2 EmbeddingSnapshot

A serialised snapshot of all tool embeddings for a tenant or gateway instance.
Stored in object storage. Used for serverless cold start optimisation.

```python
@dataclass
class EmbeddingSnapshot:
    embeddings:     dict[str, list[float]]  # ✅ tool_id → embedding vector
                                            #    vectors are L2-normalised at storage time
    version_hash:   str                     # ✅ composite sha256 of all per-tool hashes
                                            #    sorted deterministically:
                                            #    sha256(sorted([f"{id}:{hash}" for ...]))
    model_id:       str                     # ✅ embedding model that produced these vectors
                                            #    must match EmbeddingBackend.model_id at load time
    created_at:     datetime                # ✅ UTC timestamp of snapshot creation
    tool_count:     int                     # ✅ len(embeddings) — for quick validation
```

**Invariants:**
- `version_hash` is recomputed whenever any tool embedding changes
- Loading a snapshot whose `model_id` does not match the configured
  `EmbeddingBackend.model_id` throws `ConfigurationError` — vectors are
  not comparable across embedding models
- All vectors in `embeddings` are L2-normalised — dot product equals cosine similarity

---

### 7.3 VectorSearchResult

Result from a `VectorStoreBackend.query()` call. Used for large tool sets (100+)
where in-memory similarity computation is impractical.

```python
@dataclass(frozen=True)
class VectorSearchResult:
    tool_id:            str    # ✅ 🔒
    similarity_score:   float  # ✅ 🔒 ANN approximate score — may differ slightly
                               #        from exact cosine similarity
    metadata:           dict   # ✅ 🔒 name, description, tags — avoids second DB lookup
```

---

## Section 8: SchemaValidator Shapes

---

### 8.1 SanitizationResult

Return value from `InputSanitizer.sanitize()`. Tells SchemaValidator whether
the arguments are safe to pass to the downstream tool.

```python
@dataclass(frozen=True)
class SanitizationResult:
    allowed:    bool        # ✅ 🔒 True = safe to proceed
    reason:     str | None  # ? 🔒 populated if allowed=False
                            #        returned to caller in structured error
                            #        should be specific enough for debugging
                            #        but not expose internal system details
```

---

## Section 9: ExecutionSandbox Shapes

---

### 9.1 PermissionResult

Return value from `PermissionChecker.check()`.

```python
@dataclass(frozen=True)
class PermissionResult:
    allowed:    bool        # ✅ 🔒
    reason:     str | None  # ? 🔒 populated if allowed=False
                            #        NEVER returned to caller
                            #        logged internally and written to audit record only
                            #        security property: do not reveal permission structure
```

---

### 9.2 PolicyContext

Input to `ExecutionPolicy.evaluate()`. Carries the runtime context the policy
needs to make its decision.

```python
@dataclass(frozen=True)
class PolicyContext:
    timestamp:      datetime    # ✅ 🔒 UTC — for TimeWindowPolicy evaluation
    call_count:     int | None  # ? 🔒 pre-fetched count if available, else None
                                #        RateLimitPolicy will fetch if None
```

---

### 9.3 PolicyResult

Return value from `ExecutionPolicy.evaluate()`.

```python
@dataclass(frozen=True)
class PolicyResult:
    allowed:        bool        # ✅ 🔒
    reason:         str | None  # ? 🔒 populated if allowed=False
                                #        returned to caller (unlike PermissionResult.reason)
                                #        e.g. "Rate limit: 100 calls/min exceeded"
    retry_after:    int | None  # ? 🔒 seconds until retry permitted
                                #        populated by RateLimitPolicy and TimeWindowPolicy
```

---

### 9.4 ExecutionContext

Summary of ExecutionSandbox's decisions for a call. Stored on `CallContext`
for downstream plugins (UsageTracker, AuditLogger) to read.

```python
@dataclass(frozen=True)
class ExecutionContext:
    effective_timeout:      float | None    # ✅ 🔒 resolved timeout in seconds (C-1)
                                           #        None if no timeout configured at any level
    permission_result:      PermissionResult  # ✅ 🔒
    policy_result:          PolicyResult | None  # ? 🔒 None if no policy configured
    sanitization_allowed:   bool            # ✅ 🔒 True if InputSanitizer passed or not configured
    timeout_source:         str             # ✅ 🔒 which level provided the timeout:
                                           #        "request" | "tool" | "gateway" | "none"
```

---

## Section 10: RetryManager Shapes

---

### 10.1 RetryConfig

Configuration for one failure type in `StandardRetryPolicy`. Defines how
many times to retry and with what delay strategy.

```python
@dataclass(frozen=True)
class RetryConfig:
    max_attempts:           int             # ✅ total attempts including original (not just retries)
                                           #    max_attempts=1 means no retries
                                           #    max_attempts=3 means 1 original + 2 retries
    base_delay:             float = 0.0    # ✅ seconds before first retry
    backoff_factor:         float = 1.0    # ✅ 1.0=flat delay, 2.0=exponential doubling
    max_delay:              float | None = None  # ? cap on computed delay. None=no cap
    jitter:                 bool  = True   # ✅ add ±10% randomness — prevents thundering herd
    respect_retry_after:    bool  = False  # ✅ if True and FunctionResult.retry_after is set:
                                           #    use server's suggested delay instead of computed
```

**Delay computation:**
```python
delay = base_delay * (backoff_factor ** (attempt - 1))
if max_delay is not None:
    delay = min(delay, max_delay)
if jitter:
    delay += random.uniform(-delay * 0.1, delay * 0.1)
if respect_retry_after and function_result.retry_after:
    delay = function_result.retry_after
```

**Invariants:**
- `max_attempts` >= 1
- `base_delay` >= 0.0
- `backoff_factor` >= 1.0
- `max_delay` > `base_delay` if set

---

### 10.2 RetryDecision

Return value from `RetryPolicy.should_retry()`.

```python
@dataclass(frozen=True)
class RetryDecision:
    should_retry:   bool    # ✅ 🔒
    delay_seconds:  float   # ✅ 🔒 computed delay before next attempt
                            #        0.0 for immediate retry
                            #        populated even if should_retry=False (for logging)
    reason:         str     # ✅ 🔒 logged in PluginDecision — always populated
```

---

### 10.3 EscalationContext

Passed to `EscalationHandler.handle()` when RetryManager gives up on a call.
Contains the full history of what was attempted.

```python
@dataclass(frozen=True)
class EscalationContext:
    tenant_id:          str                     # ✅ 🔒
    user_id:            str | None              # ? 🔒
    request_id:         str                     # ✅ 🔒
    tool_call:          ToolCall                # ✅ 🔒
    final_result:       FunctionResult          # ✅ 🔒 the last attempt's result
    attempt_count:      int                     # ✅ 🔒 total attempts made (>= 1)
    retry_decisions:    list[RetryDecision]     # ✅ 🔒 full history — one per failed attempt
    first_attempted_at: datetime                # ✅ 🔒 UTC timestamp of first attempt
    escalated_at:       datetime                # ✅ 🔒 UTC timestamp of escalation
```

**Invariants:**
- `len(retry_decisions) == attempt_count - 1` for policy-driven stops
  (one decision per failed attempt, no decision for the final attempt that triggers escalation)
- `attempt_count` >= 1 always

---

## Section 11: UsageTracker Shapes

---

### 11.1 BudgetStatus

Return value from `BudgetProvider.get_budget_status()`. Ferrata reads
`alert_level` and acts on it. The client owns all business rules that
produce this value.

```python
@dataclass(frozen=True)
class BudgetStatus:
    alert_level:    AlertLevel      # ✅ 🔒 Ferrata's only input for budget decisions
    current_usage:  dict | None     # ? 🔒 optional — written to audit record for enrichment
                                   #        structure is client-defined
    message:        str | None      # ? 🔒 optional human-readable context
                                   #        logged and written to audit record
```

---

### 11.2 AlertLevel

```python
class AlertLevel(Enum):
    NONE        = "NONE"
    # Normal operation. No action taken by Ferrata.

    WARNING     = "WARNING"
    # Budget approaching limit. Ferrata logs warning and emits
    # ferrata.budget.alert_level gauge metric. Call proceeds.

    CRITICAL    = "CRITICAL"
    # Budget limit reached or exceeded. Ferrata BLOCKS the call
    # before tool execution. Returns structured error to caller.
    # Client owns all alerting and business rules that produce this level.
```

---

## Section 12: AuditLogger Shapes

---

### 12.1 AuditRecord

The complete audit record for one tool call pipeline execution. Written to
WAL before tool execution (partial) and updated after (complete).

```python
@dataclass
class AuditRecord:
    # ─── Schema versioning ──────────────────────────────────────────────────
    schema_version:     int             # ✅ current: 1. Incremented on breaking field changes.
    ferrata_version:    str             # ✅ Ferrata release version e.g. "1.0.0"

    # ─── Identity ───────────────────────────────────────────────────────────
    request_id:         str             # ✅ 🔒
    tenant_id:          str             # ✅ 🔒
    user_id:            str | None      # ? 🔒

    # ─── Timing ─────────────────────────────────────────────────────────────
    requested_at:       datetime        # ✅ 🔒 UTC — when gateway received request
    executed_at:        datetime | None # ? when tool execution started
                                       #    None if call was blocked before execution
    completed_at:       datetime | None # ? when pipeline fully completed
    total_latency_ms:   float | None    # ? end-to-end including all retries and delays
    tool_latency_ms:    float | None    # ? tool execution only, excluding Ferrata overhead

    # ─── Tool call ──────────────────────────────────────────────────────────
    function_name:      str             # ✅ 🔒
    tool_call_id:       str             # ✅ 🔒 LLM-assigned call ID
    raw_arguments:      dict            # ✅ REDACTED — original LLM arguments
    coerced_arguments:  dict            # ✅ REDACTED — after coercion

    # ─── Routing ────────────────────────────────────────────────────────────
    tools_available:    int             # ✅ len(all_tenant_tools)
    tools_selected:     int             # ✅ len(selected_tools)
    routing_context:    str | None      # ? REDACTED — caller-provided intent string

    # ─── Validation ─────────────────────────────────────────────────────────
    validation_errors:  list[str]       # ✅ empty list if validation passed
    coercions_applied:  list[str]       # ✅ field-level coercion log e.g. ["start_date: us_date→iso8601"]

    # ─── Execution ──────────────────────────────────────────────────────────
    outcome:            str             # ✅ FunctionResult.status value
    http_status_code:   int | None      # ?
    retry_count:        int             # ✅ 0 = succeeded on first attempt
    escalated:          bool            # ✅
    was_truncated:      bool            # ✅

    # ─── Result ─────────────────────────────────────────────────────────────
    normalised_result:  str | None      # ? REDACTED — tool output as string
                                       #    None if call was blocked before execution

    # ─── Pipeline ───────────────────────────────────────────────────────────
    plugin_decisions:   list[PluginDecision]  # ✅ complete pipeline decision log

    # ─── Integrity ──────────────────────────────────────────────────────────
    record_hash:        str             # ✅ sha256 of all fields (excluding record_hash itself)
                                       #    computed after redaction, before WAL write
                                       #    recomputed after after_call update
```

**Fields marked REDACTED** are passed through `RedactionPolicy.redact()` before
any external write. RedactionPolicy receives the full record and returns a new
record with sensitive fields replaced. The original unredacted record is never
written externally (Convention C-5).

**Invariants:**
- `schema_version` allows consumers to handle AuditRecord evolution gracefully —
  always check schema_version before parsing
- `record_hash` is computed as:
  ```python
  sha256(json.dumps(
      {k: v for k, v in record.__dict__.items() if k != "record_hash"},
      sort_keys=True,
      default=str
  )).hexdigest()
  ```
- `requested_at` is always populated — it is the timestamp of record creation
- All other timing fields may be None if the call was blocked before that stage

---

## Section 13: Error Enums

All error enums used across the pipeline. Grouped by plugin.

---

### 13.1 IsolationError (TenantIsolation)

```python
class IsolationError(Enum):
    MISSING_TENANT_ID           = "MISSING_TENANT_ID"
    # No tenant_id on request, no default_tenant_id configured.

    AUTHENTICATION_FAILED       = "AUTHENTICATION_FAILED"
    # RequestAuthenticator.authenticate() returned False.

    AUTH_SERVICE_UNAVAILABLE    = "AUTH_SERVICE_UNAVAILABLE"
    # RequestAuthenticator.authenticate() threw an infrastructure exception.

    REPOSITORY_UNAVAILABLE      = "REPOSITORY_UNAVAILABLE"
    # TenantToolRepository.get_tools_for_tenant() threw an infrastructure exception.
```

---

### 13.2 RouterError (SemanticRouter)

```python
class RouterError(Enum):
    EMBEDDING_FAILED            = "EMBEDDING_FAILED"
    # EmbeddingBackend.embed() threw an exception for the user message.
    # Pipeline stops.

    VECTOR_STORE_UNAVAILABLE    = "VECTOR_STORE_UNAVAILABLE"
    # VectorStoreBackend.query() threw an exception and no fallback available.
    # Pipeline stops.
```

---

### 13.3 ValidationError (SchemaValidator)

```python
class ValidationError(Enum):
    TOOL_NOT_IN_CONTEXT         = "TOOL_NOT_IN_CONTEXT"
    # LLM called a tool not present in selected_tools.
    # Possible prompt injection or router misconfiguration. Log as warning.

    INPUT_TOO_LARGE             = "INPUT_TOO_LARGE"
    # Serialised arguments exceed effective max_input_size_kb.

    VALIDATION_FAILED           = "VALIDATION_FAILED"
    # One or more fields invalid, coercion not possible.
    # Structured error returned to LLM — does NOT throw exception.

    OUTPUT_TYPE_VIOLATION       = "OUTPUT_TYPE_VIOLATION"
    # Tool returned bytes, class instance, or other disallowed type.
    # Non-fatal — str() conversion attempted.
```

---

### 13.4 SandboxError (ExecutionSandbox)

```python
class SandboxError(Enum):
    # ─── Sanitization ───────────────────────────────────────────────────────
    INPUT_TOO_LARGE             = "INPUT_TOO_LARGE"
    NULL_REQUIRED_FIELD         = "NULL_REQUIRED_FIELD"
    SANITIZATION_FAILED         = "SANITIZATION_FAILED"

    # ─── Permission ─────────────────────────────────────────────────────────
    PERMISSION_DENIED           = "PERMISSION_DENIED"
    PERMISSION_SERVICE_UNAVAILABLE = "PERMISSION_SERVICE_UNAVAILABLE"

    # ─── Policy ─────────────────────────────────────────────────────────────
    RATE_LIMITED                = "RATE_LIMITED"
    OUTSIDE_TIME_WINDOW         = "OUTSIDE_TIME_WINDOW"
    DOWNSTREAM_RATE_LIMIT       = "DOWNSTREAM_RATE_LIMIT"
    POLICY_SERVICE_UNAVAILABLE  = "POLICY_SERVICE_UNAVAILABLE"
```

---

### 13.5 AuditError (AuditLogger)

```python
class AuditError(Enum):
    REDACTION_FAILED            = "REDACTION_FAILED"
    # RedactionPolicy.redact() threw an exception.
    # BLOCKS the call — never emit unredacted record.

    WAL_WRITE_FAILED            = "WAL_WRITE_FAILED"
    # AuditWAL.write() threw an exception.
    # BLOCKS the call — cannot execute a tool we cannot audit.
```

---

### 13.6 ConfigurationError (Gateway startup)

```python
class ConfigurationError(Enum):
    EMBEDDING_MODEL_MISMATCH        = "EMBEDDING_MODEL_MISMATCH"
    # EmbeddingBackend.model_id differs from model_id stored in tool embeddings.
    # Gateway startup fails. Re-embed all tools before restarting.

    VALIDATOR_NOT_FOUND             = "VALIDATOR_NOT_FOUND"
    # x-ferrata-validator references a name not registered at gateway init.
    # Gateway startup fails.

    AMBIGUOUS_TYPE_VALIDATOR        = "AMBIGUOUS_TYPE_VALIDATOR"
    # Two or more registered validators returned can_handle=True for the same field.
    # Gateway startup fails. Resolve by declaring x-ferrata-validator explicitly.

    PIPELINE_ORDER_VIOLATION        = "PIPELINE_ORDER_VIOLATION"
    # Plugin registered in invalid order (e.g. SchemaValidator before TenantIsolation).
    # Gateway startup fails.
```

---

## Section 14: Gateway Configuration

`ToolGateway` is configured once at initialisation. All plugin instances are
passed in at this level.

```python
ToolGateway(
    # ─── Required ───────────────────────────────────────────────────────────
    tenant_repository=SQLiteTenantToolRepository(),
    # TenantToolRepository — provides tenant-scoped tool lists

    # ─── Embedding (shared by Tool Registry and SemanticRouter) ─────────────
    embedding_backend=LocalEmbedder(),
    # EmbeddingBackend — used for tool embedding at registration time
    #                    and user message embedding at query time
    # Default: LocalEmbedder (sentence-transformers, no API call, no cost)

    # ─── Plugins (in pipeline order) ────────────────────────────────────────
    tenant_isolation=TenantIsolation(),
    semantic_router=SemanticRouter(),
    schema_validator=SchemaValidator(),
    execution_sandbox=ExecutionSandbox(),
    retry_manager=RetryManager(),
    usage_tracker=UsageTracker(),
    audit_logger=AuditLogger(),

    # ─── OTel (shared by UsageTracker and AuditLogger) ──────────────────────
    otel_endpoint=None,
    # str | None — OTLP endpoint. None = ConsoleSpanExporter (development)

    otel_service_name="ferrata",
    otel_resource_attributes={},
    # dict — additional OTel resource attributes

    # ─── Startup behaviour ───────────────────────────────────────────────────
    on_plugin_order_violation="error",
    # "error" | "warn" — default: "error"
    # Controls behaviour when plugins are registered in invalid order

    startup_timeout=30.0,
    # float — seconds to allow for WAL replay and embedding checks at startup
    # None = no startup timeout
)
```

**Gateway methods:**

```python
async def startup(self) -> None:
    """
    Must be called before any requests are served.
    Performs: WAL replay, embedding staleness check, plugin validation,
    configuration error checks (model mismatch, ambiguous validators).
    Sets is_ready=True on completion.
    """

async def get_tools(
    self,
    message: str,
    tenant_id: str,
    options: RequestOptions | None = None
) -> list[RankedTool]:
    """
    Called BEFORE the LLM API call.
    Runs TenantIsolation and SemanticRouter only.
    Returns the ranked tool list to send to the LLM.
    """

async def execute(
    self,
    tool_call: ToolCall,
    tenant_id: str,
    message: str,
    options: RequestOptions | None = None
) -> CallResult:
    """
    Called AFTER the LLM responds with a tool call.
    Runs the full pipeline.
    Application owns the LLM call and conversation history.
    """

@property
def is_ready(self) -> bool:
    """
    False during startup() execution.
    True after startup() completes successfully.
    Expose via /health/ready for load balancer integration.
    """

async def shutdown(self) -> None:
    """
    Flush OTel buffers, close DB connections, finalise WAL.
    Call during graceful shutdown.
    """
```

---

*Core Data Models spec complete.*
*Document 2 (Plugin Specifications) and Document 3 (Infrastructure & Integration) to follow.*
