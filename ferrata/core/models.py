"""
Ferrata — Core Data Models

All dataclasses used across the pipeline.
This is the single source of truth for every data shape in Ferrata.

See: Core Data Models spec (Document 1) for full field documentation,
invariants, and ownership rules.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ferrata.core.enums import (
    AlertLevel,
    FunctionResultStatus,
)


# ─── Section 1: Gateway-Level Shapes ────────────────────────────────────────

@dataclass(frozen=True)
class ToolCall:
    """
    The LLM's tool call in Ferrata's canonical internal format.
    Adopts the LangChain canonical format — LangChain/LiteLLM users pass directly.
    Direct SDK users normalise before calling Ferrata.

    Frozen — no field may be modified after construction.
    """
    name: str
    """Function name exactly as registered in tool registry. Must not be empty."""

    args: dict[str, Any]
    """Arguments as parsed by the LLM — unvalidated at this point. May be empty dict."""

    id: str
    """LLM-assigned unique call ID. Used to correlate tool result with tool call. Must not be empty."""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ToolCall.name must not be empty")
        if not self.id:
            raise ValueError("ToolCall.id must not be empty")
        if self.args is None:
            # Allow None args to be normalised to empty dict
            object.__setattr__(self, "args", {})


@dataclass
class RequestOptions:
    """
    Per-request overrides supplied by the caller.
    All fields are optional — absent fields fall through to per-tool
    or gateway defaults per Convention C-1 (three-level resolution).
    """
    timeout: float | None = None
    """Seconds — overrides per-tool and gateway default."""

    max_tools: int | None = None
    """SemanticRouter top-K cap override."""

    min_similarity: float | None = None
    """
    SemanticRouter similarity floor override.
    Must satisfy: 0.0 <= min_similarity <= 1.0
    """

    top_p: float | None = None
    """
    SemanticRouter nucleus selection override.
    Must satisfy: 0.0 < top_p <= 1.0
    Cannot be 0.0 — a nucleus of zero probability selects no tools.
    """

    always_include_top: int | None = None
    """SemanticRouter safety net override."""

    coerce: bool | None = None
    """SchemaValidator coercion toggle override."""

    strict_output: bool | None = None
    """SchemaValidator output validation override."""

    skip_policy: bool = False
    """
    ExecutionSandbox policy bypass — for internal/admin calls only.
    AuditLogger records this flag unconditionally.
    """

    routing_context: str | None = None
    """
    Short intent statement for SemanticRouter (~200 chars, 1-2 sentences).
    Expresses what the user wants RIGHT NOW — not a conversation summary.
    SemanticRouter embeds this if present, falls back to message if absent.
    Recommended for multi-turn applications where raw message is ambiguous.
    """

    def __post_init__(self) -> None:
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("RequestOptions.timeout must be > 0.0")
        if self.max_tools is not None and self.max_tools < 1:
            raise ValueError("RequestOptions.max_tools must be >= 1")
        if self.min_similarity is not None:
            if not (0.0 <= self.min_similarity <= 1.0):
                raise ValueError("RequestOptions.min_similarity must satisfy 0.0 <= value <= 1.0")
        if self.top_p is not None:
            if not (0.0 < self.top_p <= 1.0):
                raise ValueError(
                    "RequestOptions.top_p must satisfy 0.0 < value <= 1.0 "
                    "(cannot be 0.0 — a nucleus of zero probability selects no tools)"
                )
        if self.always_include_top is not None and self.always_include_top < 0:
            raise ValueError("RequestOptions.always_include_top must be >= 0")
        if self.routing_context is not None and len(self.routing_context) > 500:
            # Soft warning — not a hard error. 200 chars recommended, 500 hard limit.
            import warnings
            warnings.warn(
                f"RequestOptions.routing_context is {len(self.routing_context)} chars. "
                "Recommended maximum is ~200 chars (1-2 sentences). "
                "Long routing_context strings degrade embedding quality.",
                UserWarning,
                stacklevel=2,
            )


@dataclass(frozen=True)
class TenantIdentity:
    """
    Carries the identity context for a request.
    Frozen — immutable for the lifetime of the request (Convention C-2).
    """
    tenant_id: str
    """Tenant identifier. Must not be empty."""

    user_id: str | None
    """User identifier within the tenant. Optional."""

    request_id: str
    """Unique request identifier. Auto-generated by gateway if not supplied. Must not be empty."""

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValueError("TenantIdentity.tenant_id must not be empty")
        if not self.request_id:
            raise ValueError("TenantIdentity.request_id must not be empty")


# ─── Section 2: ToolDefinition ───────────────────────────────────────────────

@dataclass(frozen=True)
class RateLimit:
    """
    Declares a known downstream API rate limit on a tool.
    ExecutionSandbox creates a proactive RateLimitPolicy automatically from this.
    """
    calls: int
    """Maximum calls permitted."""

    window_seconds: int
    """Per this window in seconds."""

    def __post_init__(self) -> None:
        if self.calls < 1:
            raise ValueError("RateLimit.calls must be >= 1")
        if self.window_seconds < 1:
            raise ValueError("RateLimit.window_seconds must be >= 1")


@dataclass(frozen=True)
class ToolDefinition:
    """
    Represents a single registered tool.
    Constructed at registration time. Read-only at pipeline execution time.
    """
    # Identity
    tool_id: str
    """Unique tool identifier (registry-assigned UUID)."""

    name: str
    """
    Function name — must be unique within tenant scope.
    Pattern: ^[a-z][a-z0-9_]*$ (lowercase, underscores, no spaces).
    """

    version: int
    """Monotonically increasing version number. Starts at 1."""

    checksum: str
    """
    SHA-256 of name + description + str(sorted(tags)).
    Dual purpose: tamper detection AND embedding staleness detection.
    Excludes administrative fields (owner, timeout, schedule, rate limit).
    """

    # Semantic content — these fields drive embedding
    description: str
    """Natural language description — what this tool does. Must not be empty."""

    tags: tuple[str, ...]
    """Semantic tags — included in embedding input."""

    # Schema
    input_schema: dict[str, Any]
    """JSON Schema for input arguments."""

    output_schema: dict[str, Any] | None
    """JSON Schema for output — optional."""

    # Ownership
    owner: str
    """Team or system that owns this tool."""

    tenant_ids: tuple[str, ...]
    """Tenants permitted to use this tool. Empty tuple = no tenants have access."""

    # Execution configuration
    timeout_override: float | None = None
    """Per-tool timeout in seconds (Convention C-1). None = use gateway default."""

    max_input_size_kb: float | None = None
    """Per-tool input size limit (Convention C-1). None = use gateway default."""

    max_output_size_kb: float | None = None
    """Per-tool output size limit (Convention C-1). None = use gateway default."""

    downstream_rate_limit: RateLimit | None = None
    """
    Known downstream API rate limit.
    ExecutionSandbox auto-creates proactive RateLimitPolicy from this.
    """

    # Lifecycle
    is_active: bool = True
    """Inactive tools are excluded from all tenant tool sets."""

    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self) -> None:
        import re
        if not self.name:
            raise ValueError("ToolDefinition.name must not be empty")
        if not re.match(r'^[a-z][a-z0-9_]*$', self.name):
            raise ValueError(
                f"ToolDefinition.name '{self.name}' must match ^[a-z][a-z0-9_]*$ "
                "(lowercase, digits, underscores only, must start with letter)"
            )
        if not self.description:
            raise ValueError("ToolDefinition.description must not be empty (it drives embedding)")
        if self.version < 1:
            raise ValueError("ToolDefinition.version must be >= 1")

    @classmethod
    def compute_checksum(cls, name: str, description: str, tags: tuple[str, ...]) -> str:
        """
        Compute the per-tool hash from semantic fields only.
        Used to detect embedding staleness — administrative field changes
        do not trigger re-embedding.
        """
        content = name + description + str(sorted(tags))
        return hashlib.sha256(content.encode()).hexdigest()


# ─── Section 7: SemanticRouter Shapes ────────────────────────────────────────

@dataclass(frozen=True)
class RankedTool:
    """
    A tool definition enriched with its similarity score from SemanticRouter.
    Replaces raw ToolDefinition in the pipeline after SemanticRouter runs.
    """
    tool: ToolDefinition
    similarity_score: float
    """Cosine similarity to routing query. In [0.0, 1.0] for standard text embedding models."""

    rank: int
    """1-based. 1 = most similar. Unique within a selected_tools list."""

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("RankedTool.rank must be >= 1")


@dataclass
class EmbeddingSnapshot:
    """
    A serialised snapshot of all tool embeddings.
    Stored in object storage. Used for serverless cold start optimisation.
    """
    embeddings: dict[str, list[float]]
    """tool_id → L2-normalised embedding vector."""

    version_hash: str
    """
    Composite SHA-256 of all per-tool hashes — computed deterministically:
    sha256("".join(sorted([f"{tool_id}:{tool_hash}" for ...])))
    """

    model_id: str
    """Embedding model that produced these vectors. Must match EmbeddingBackend.model_id at load time."""

    created_at: datetime
    tool_count: int
    """len(embeddings) — for quick validation on load."""

    def validate_model_id(self, configured_model_id: str) -> None:
        """
        Validate snapshot was produced by the same embedding model as currently configured.
        Raises EmbeddingModelMismatchError if they differ.
        """
        if self.model_id != configured_model_id:
            from ferrata.core.exceptions import EmbeddingModelMismatchError
            raise EmbeddingModelMismatchError(
                stored_model=self.model_id,
                configured_model=configured_model_id,
            )


@dataclass(frozen=True)
class VectorSearchResult:
    """
    Result from VectorStoreBackend.query().
    Used for large tool sets (100+) where in-memory similarity is impractical.
    """
    tool_id: str
    similarity_score: float
    """ANN approximate score — may differ slightly from exact cosine similarity."""

    metadata: dict[str, Any]
    """name, description, tags — avoids second DB lookup."""


# ─── Section 8: SchemaValidator Shapes ───────────────────────────────────────

@dataclass(frozen=True)
class SanitizationResult:
    """Return value from InputSanitizer.sanitize()."""
    allowed: bool
    reason: str | None = None
    """
    Populated if allowed=False.
    Returned to caller in structured error — should be specific enough for
    debugging but not expose internal system details.
    """


# ─── Section 9: ExecutionSandbox Shapes ──────────────────────────────────────

@dataclass(frozen=True)
class PermissionResult:
    """Return value from PermissionChecker.check()."""
    allowed: bool
    reason: str | None = None
    """
    Populated if allowed=False.
    NEVER returned to caller — logged internally and written to audit record only.
    Security property: do not reveal permission structure to potential attackers.
    """


@dataclass(frozen=True)
class PolicyContext:
    """Input to ExecutionPolicy.evaluate()."""
    timestamp: datetime
    """UTC — for TimeWindowPolicy evaluation."""

    call_count: int | None = None
    """Pre-fetched count if available. RateLimitPolicy will fetch if None."""


@dataclass(frozen=True)
class PolicyResult:
    """Return value from ExecutionPolicy.evaluate()."""
    allowed: bool
    reason: str | None = None
    """
    Populated if allowed=False.
    Returned to caller (unlike PermissionResult.reason).
    e.g. "Rate limit: 100 calls/min exceeded"
    """

    retry_after: int | None = None
    """Seconds until retry permitted. Populated by RateLimitPolicy and TimeWindowPolicy."""


@dataclass(frozen=True)
class ExecutionContext:
    """
    Summary of ExecutionSandbox's decisions for a call.
    Stored on CallContext for downstream plugins (UsageTracker, AuditLogger).
    """
    effective_timeout: float | None
    """Resolved timeout in seconds (Convention C-1). None if no timeout configured."""

    permission_result: PermissionResult
    policy_result: PolicyResult | None
    """None if no ExecutionPolicy configured."""

    sanitization_allowed: bool
    """True if InputSanitizer passed or not configured."""

    timeout_source: str
    """Which level provided the timeout: "request" | "tool" | "gateway" | "none"."""


# ─── Section 10: RetryManager Shapes ─────────────────────────────────────────

@dataclass(frozen=True)
class RetryConfig:
    """
    Configuration for one failure type in StandardRetryPolicy.
    Defines how many times to retry and with what delay strategy.
    """
    max_attempts: int
    """
    Total attempts including original (not just retries).
    max_attempts=1 means no retries.
    max_attempts=3 means 1 original + 2 retries.
    """

    base_delay: float = 0.0
    """Seconds before first retry."""

    backoff_factor: float = 1.0
    """1.0 = flat delay. 2.0 = exponential doubling."""

    max_delay: float | None = None
    """Cap on computed delay. None = no cap."""

    jitter: bool = True
    """Add ±10% randomness — prevents thundering herd problem."""

    respect_retry_after: bool = False
    """
    If True and FunctionResult.retry_after is set:
    use server's suggested delay instead of computed delay.
    """

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("RetryConfig.max_attempts must be >= 1")
        if self.base_delay < 0.0:
            raise ValueError("RetryConfig.base_delay must be >= 0.0")
        if self.backoff_factor < 1.0:
            raise ValueError("RetryConfig.backoff_factor must be >= 1.0")
        if self.max_delay is not None and self.max_delay <= self.base_delay:
            raise ValueError("RetryConfig.max_delay must be > base_delay")

    def compute_delay(self, attempt: int, retry_after: int | None = None) -> float:
        """
        Compute delay for a given attempt number.
        attempt: 1-based (1 = first retry after first failure).
        retry_after: server-suggested delay in seconds (Convention C-4: always seconds).
        """
        import random

        if self.respect_retry_after and retry_after is not None:
            return float(retry_after)

        delay = self.base_delay * (self.backoff_factor ** (attempt - 1))

        if self.max_delay is not None:
            delay = min(delay, self.max_delay)

        if self.jitter and delay > 0:
            jitter_amount = delay * 0.1
            delay += random.uniform(-jitter_amount, jitter_amount)
            delay = max(0.0, delay)  # never negative

        return delay


@dataclass(frozen=True)
class RetryDecision:
    """Return value from RetryPolicy.should_retry()."""
    should_retry: bool
    delay_seconds: float
    """
    Computed delay before next attempt. 0.0 for immediate retry.
    Populated even if should_retry=False (for logging).
    """

    reason: str
    """Logged in PluginDecision. Always populated."""


@dataclass(frozen=True)
class EscalationContext:
    """
    Passed to EscalationHandler.handle() when RetryManager gives up.
    Contains the full history of what was attempted.
    """
    tenant_id: str
    user_id: str | None
    request_id: str
    tool_call: ToolCall
    final_result: "FunctionResult"
    attempt_count: int
    """Total attempts made (>= 1)."""

    retry_decisions: tuple[RetryDecision, ...]
    """
    Full history — one per failed attempt.
    len(retry_decisions) == attempt_count - 1 for policy-driven stops.
    """

    first_attempted_at: datetime
    escalated_at: datetime


# ─── Section 5: FunctionResult ───────────────────────────────────────────────

# Defined after EscalationContext to avoid forward reference issues

@dataclass(frozen=True)
class FunctionResult:
    """
    Classified outcome of a single tool execution attempt.
    Produced by ExecutionSandbox (blocks/timeouts) or tool execution wrapper.
    RetryManager reads this to decide whether to retry.
    Frozen — constructed once per attempt, never modified.
    """
    status: FunctionResultStatus
    latency_ms: float
    """Tool execution time in milliseconds. Excludes Ferrata overhead. Always >= 0.0."""

    http_status_code: int | None = None
    """HTTP status from downstream, if applicable."""

    retry_after: int | None = None
    """
    Seconds until retry permitted. Always in SECONDS — Convention C-4.
    Tool authors normalise from whatever format their downstream uses
    (milliseconds, Unix timestamp, header vs response body).
    """

    error_message: str | None = None
    """Human-readable error detail — for logging."""

    raw_result: dict | str | list | Any | None = None
    """Tool return value. None on failure."""

    def __post_init__(self) -> None:
        if self.latency_ms < 0.0:
            raise ValueError("FunctionResult.latency_ms must be >= 0.0")
        if self.retry_after is not None and self.retry_after <= 0:
            raise ValueError("FunctionResult.retry_after must be a positive integer (seconds)")

    @property
    def is_success(self) -> bool:
        return self.status == FunctionResultStatus.SUCCESS

    @property
    def should_hard_escalate(self) -> bool:
        """True if RetryPolicy should never be consulted — always escalate immediately."""
        from ferrata.core.enums import HARD_ESCALATE_STATUSES
        return self.status in HARD_ESCALATE_STATUSES


# ─── Section 11: UsageTracker Shapes ─────────────────────────────────────────

@dataclass(frozen=True)
class BudgetStatus:
    """
    Return value from BudgetProvider.get_budget_status().
    Ferrata reads alert_level and acts on it.
    Client owns all business rules that produce this value.
    """
    alert_level: AlertLevel = AlertLevel.NONE
    current_usage: dict[str, Any] | None = None
    """Optional — written to audit record for enrichment. Structure is client-defined."""

    message: str | None = None
    """Optional human-readable context. Logged and written to audit record."""


# ─── Section 6: PluginDecision ───────────────────────────────────────────────

@dataclass(frozen=True)
class PluginDecision:
    """
    A structured record of what one plugin decided during one hook execution.
    Appended to CallContext.plugin_decisions by every plugin after every hook.
    """
    plugin_name: str
    """e.g. "TenantIsolation", "ExecutionSandbox.Permission"."""

    action: str
    """Plugin-specific action value. See Document 1 Section 6 for values by plugin."""

    detail: str
    """Human-readable explanation of the decision."""

    timestamp: datetime
    """UTC timestamp when decision was made."""

    latency_ms: float
    """Time taken by this plugin hook in milliseconds."""

    def __post_init__(self) -> None:
        if self.latency_ms < 0.0:
            raise ValueError("PluginDecision.latency_ms must be >= 0.0")


# ─── Section 3: CallContext ───────────────────────────────────────────────────

@dataclass
class CallContext:
    """
    The pipeline's shared mutable state.
    Passed through every plugin in order.

    Field ownership is strictly enforced — see Document 1 Section 3
    for the complete ownership table.

    🔒 Immutable fields: set by gateway, never modified.
    📎 Once-set fields: set by exactly one plugin, never modified by others.
    🔁 Append-only fields: items added but never removed or modified.
    """

    # ─── Identity (🔒 Immutable — set by gateway) ───────────────────────────
    tenant_id: str
    user_id: str | None
    request_id: str
    message: str
    """Raw user message — for audit and LLM conversation. Never used by SemanticRouter directly."""

    tool_call: ToolCall
    options: RequestOptions

    routing_context: str | None
    """
    Short intent statement (~200 chars). SemanticRouter embeds this if present,
    falls back to message if absent. Set from RequestOptions.routing_context.
    """

    _started_at: datetime = field(default_factory=datetime.utcnow)
    """Gateway sets at pipeline start — for end-to-end latency calculation."""

    # ─── TenantIsolation outputs (📎 Once-set) ──────────────────────────────
    all_tenant_tools: list[ToolDefinition] = field(default_factory=list)
    """Complete scoped tool set for this tenant. Set once, never modified."""

    # ─── SemanticRouter outputs (📎 Once-set) ───────────────────────────────
    selected_tools: list[RankedTool] = field(default_factory=list)
    """Ranked subset of all_tenant_tools. Set once, never modified."""

    # ─── SchemaValidator outputs (📎 Once-set) ──────────────────────────────
    raw_arguments: dict[str, Any] = field(default_factory=dict)
    """Deep copy of tool_call.args before any coercion. Never modified."""

    coerced_arguments: dict[str, Any] = field(default_factory=dict)
    """Arguments after type coercion and sanitization."""

    validation_errors: list[str] = field(default_factory=list)
    """Empty list if validation passed."""

    # ─── ExecutionSandbox outputs (📎 Once-set) ─────────────────────────────
    execution_context: ExecutionContext | None = None
    """Timeout, permission result, policy result. Set by ExecutionSandbox."""

    # ─── Pipeline decision log (🔁 Append-only) ─────────────────────────────
    plugin_decisions: list[PluginDecision] = field(default_factory=list)
    """One record appended per plugin per hook. Order reflects pipeline execution order."""

    # ─── Internal — not for external consumers ───────────────────────────────
    _wal_id: str | None = None
    """AuditLogger internal — WAL entry ID. Not part of public CallContext contract."""

    def append_decision(self, decision: PluginDecision) -> None:
        """Append a plugin decision. The only permitted mutation of plugin_decisions."""
        self.plugin_decisions.append(decision)

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds since pipeline started."""
        delta = datetime.utcnow() - self._started_at
        return delta.total_seconds() * 1000


# ─── Section 4: CallResult ────────────────────────────────────────────────────

@dataclass
class CallResult:
    """
    The gateway's response to the caller after the pipeline completes.
    Progressively populated by after_call plugins.
    """

    # Identity
    request_id: str
    """Mirrors CallContext.request_id."""

    # SchemaValidator outputs
    raw_result: dict | str | list | Any | None = None
    """Raw return value from tool function. None if tool was blocked before execution."""

    normalised_result: str | None = None
    """Serialised, size-limited result string. None if tool was blocked."""

    was_truncated: bool = False
    """True if result exceeded max_output_size_kb."""

    # RetryManager outputs
    final_result: FunctionResult | None = None
    """Outcome after all retry attempts."""

    retry_count: int = 0
    """Total retries. 0 = succeeded on first attempt."""

    escalated: bool = False
    """True if EscalationHandler was called."""

    @property
    def succeeded(self) -> bool:
        """True if final_result.status == SUCCESS."""
        if self.final_result is None:
            return False
        return self.final_result.status == FunctionResultStatus.SUCCESS


# ─── Section 12: AuditRecord ─────────────────────────────────────────────────

@dataclass
class AuditRecord:
    """
    Complete audit record for one tool call pipeline execution.
    Written to WAL before tool execution (partial) and updated after (complete).

    Fields marked REDACTED are passed through RedactionPolicy.redact()
    before any external write (Convention C-5).
    """

    # Schema versioning
    schema_version: int = 1
    """Incremented on breaking field changes. Consumers check this before parsing."""

    ferrata_version: str = "0.1.0"
    """Ferrata release version."""

    # Identity
    request_id: str = ""
    tenant_id: str = ""
    user_id: str | None = None

    # Timing
    requested_at: datetime = field(default_factory=datetime.utcnow)
    """UTC — when gateway received request. Always populated."""

    executed_at: datetime | None = None
    """When tool execution started. None if call was blocked."""

    completed_at: datetime | None = None
    total_latency_ms: float | None = None
    tool_latency_ms: float | None = None

    # Tool call
    function_name: str = ""
    tool_call_id: str = ""
    raw_arguments: dict[str, Any] = field(default_factory=dict)
    """REDACTED before external write."""

    coerced_arguments: dict[str, Any] = field(default_factory=dict)
    """REDACTED before external write."""

    # Routing
    tools_available: int = 0
    tools_selected: int = 0
    routing_context: str | None = None
    """REDACTED before external write."""

    # Validation
    validation_errors: list[str] = field(default_factory=list)
    coercions_applied: list[str] = field(default_factory=list)

    # Execution
    outcome: str = ""
    """FunctionResult.status value."""

    http_status_code: int | None = None
    retry_count: int = 0
    escalated: bool = False
    was_truncated: bool = False

    # Result
    normalised_result: str | None = None
    """REDACTED before external write. None if call was blocked."""

    # Pipeline
    plugin_decisions: list[PluginDecision] = field(default_factory=list)

    # Integrity
    record_hash: str = ""
    """
    SHA-256 of all fields (excluding record_hash itself).
    Computed after redaction, before WAL write.
    """

    def compute_hash(self) -> str:
        """
        Compute SHA-256 hash of all fields except record_hash.
        Called after redaction to produce the tamper-evident record_hash.
        """
        data = {
            k: v
            for k, v in self.__dict__.items()
            if k != "record_hash"
        }
        serialised = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialised.encode()).hexdigest()

    def finalise_hash(self) -> None:
        """Compute and store record_hash. Call after redaction, before writing."""
        self.record_hash = self.compute_hash()

    def verify_hash(self) -> bool:
        """Return True if record_hash matches computed hash. For tamper detection."""
        return self.record_hash == self.compute_hash()
