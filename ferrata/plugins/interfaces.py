"""
Ferrata — Plugin Interfaces

Abstract base classes for every extensible component in Ferrata.
Implement these to plug in your own backends, policies, and validators.

Organised by pipeline order:
  1. TenantIsolation     — RequestAuthenticator, TenantToolRepository
  2. SemanticRouter      — EmbeddingBackend, EmbeddingCache, SnapshotBackend,
                           VectorStoreBackend
  3. SchemaValidator     — TypeValidator, InputSanitizer
  4. ExecutionSandbox    — PermissionChecker, ExecutionPolicy, AtomicCounter
  5. RetryManager        — RetryPolicy, EscalationHandler
  6. UsageTracker        — BudgetProvider
  7. AuditLogger         — RedactionPolicy, AuditWAL
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from ferrata.core.models import (
    AuditRecord,
    BudgetStatus,
    EmbeddingSnapshot,
    EscalationContext,
    FunctionResult,
    PermissionResult,
    PolicyContext,
    PolicyResult,
    RetryDecision,
    SanitizationResult,
    ToolDefinition,
    VectorSearchResult,
)


# ─── 1. TenantIsolation interfaces ───────────────────────────────────────────

class RequestAuthenticator(ABC):
    """
    Authenticates an incoming request before the pipeline runs.

    If not configured, tenant_id is trusted as-is (NoAuthenticator default).
    This must be a conscious decision — document it explicitly in your
    gateway configuration.
    """

    @abstractmethod
    async def authenticate(
        self,
        tenant_id: str,
        headers: dict[str, str],
    ) -> bool:
        """
        Return True if the request is authenticated, False to reject.

        Must NOT throw an exception for auth failures — return False instead.
        Only throw an exception for unexpected infrastructure failures
        (e.g. auth service unreachable).

        On False: TenantIsolation rejects with IsolationError.AUTHENTICATION_FAILED.
        On exception: TenantIsolation rejects with IsolationError.AUTH_SERVICE_UNAVAILABLE.
        """
        ...


class TenantToolRepository(ABC):
    """
    Provides the set of tools a given tenant is permitted to use.

    This is Ferrata's tenant isolation boundary — every tool call is scoped
    through this interface before anything else runs.
    """

    @abstractmethod
    async def get_tools_for_tenant(self, tenant_id: str) -> list[ToolDefinition]:
        """
        Return all active tools this tenant is permitted to see and call.

        Returns empty list if tenant exists but has no tools.
        Returns empty list if tenant_id is unknown.

        Never throws an exception for unknown tenant — empty list is correct
        behaviour and a security property (prevents tenant enumeration).
        Only throws an exception for infrastructure failures.

        On exception: TenantIsolation rejects with IsolationError.REPOSITORY_UNAVAILABLE.
        """
        ...


# ─── 2. SemanticRouter interfaces ────────────────────────────────────────────

class EmbeddingBackend(ABC):
    """
    Computes text embeddings. Configured at gateway level — shared by:
      - Tool Registry (write path): embeds tool descriptions at registration time
      - SemanticRouter (read path): embeds user message / routing_context at query time

    Single configuration point ensures both components always use the same model,
    making similarity scores directly comparable.
    """

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """
        Return L2-normalised embedding vector for the given text.

        Called by Tool Registry at tool registration time.
        Called by SemanticRouter for the user message / routing_context at query time.
        Never called for tool descriptions at query time or Lambda cold start —
        those are pre-computed, stored, and loaded from cache or snapshot.

        Throws an exception on infrastructure failure (connection error, API error).
        """
        ...

    @property
    @abstractmethod
    def model_id(self) -> str:
        """
        Unique identifier for this embedding model (e.g. "text-embedding-3-small").
        Compared against the model_id stored with tool embeddings at gateway startup.
        Mismatch raises EmbeddingModelMismatchError — gateway will not start.
        """
        ...


class EmbeddingCache(ABC):
    """
    Per-instance cache of pre-computed tool embeddings.
    Avoids hitting the embedding API for unchanged tools.

    Failures are always non-fatal — a cache miss is always acceptable.
    Never block a tool call because the cache is unavailable.
    """

    @abstractmethod
    async def get(self, tool_id: str, version: int) -> list[float] | None:
        """
        Return cached embedding for this tool at this version.
        Return None on cache miss — caller will fetch from DB.
        Never throws an exception.
        """
        ...

    @abstractmethod
    async def set(
        self,
        tool_id: str,
        version: int,
        embedding: list[float],
    ) -> None:
        """
        Store embedding for this tool version.
        Fire and forget — failures are logged but never raised.
        """
        ...

    @abstractmethod
    async def get_version_hash(self) -> str | None:
        """
        Return the composite version hash representing the current state
        of all tool embeddings stored in this cache.
        Used to detect snapshot staleness on cold start.
        Return None if no hash is stored yet.
        Never throws an exception.
        """
        ...


class SnapshotBackend(ABC):
    """
    Object storage for serialised embedding snapshots.

    Used for serverless cold start optimisation — loading a snapshot from
    S3/GCS/R2 is far faster than fetching all embeddings from a DB.
    The snapshot is loaded once per cold start, then all similarity
    computation happens in-memory for the lifetime of the warm instance.

    Not needed for persistent server deployments where the DB is local
    and embeddings can be loaded directly.
    """

    @abstractmethod
    async def load(self) -> EmbeddingSnapshot | None:
        """
        Download and deserialise the current embedding snapshot.
        Return None if no snapshot exists yet.
        Throws an exception on infrastructure failure (network, permissions).
        On exception: SemanticRouter falls back to DB retrieval — non-fatal.
        """
        ...

    @abstractmethod
    async def save(self, snapshot: EmbeddingSnapshot) -> None:
        """
        Serialise and upload the given snapshot to object storage.
        Called automatically after any tool registration or update.
        Throws an exception on infrastructure failure.
        """
        ...


class VectorStoreBackend(ABC):
    """
    Approximate nearest-neighbour (ANN) vector search backend.

    Used for large tool sets (100+ tools per tenant) where loading all
    embeddings into memory per request is impractical.
    For smaller deployments, SemanticRouter computes similarity in-process
    without this backend.
    """

    @abstractmethod
    async def query(
        self,
        query_embedding: list[float],
        top_k: int,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """
        Return the top_k most similar tools for this tenant.
        Uses ANN search — does not load all embeddings into memory.
        Results are approximate — scores may differ slightly from exact cosine.
        Throws an exception on infrastructure failure.
        """
        ...

    @abstractmethod
    async def upsert(
        self,
        tool_id: str,
        version: int,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        """
        Insert or update a tool's embedding in the vector store.
        Called at tool registration time only — never at query time.
        metadata should include name, description, tags for result enrichment.
        Throws an exception on infrastructure failure.
        """
        ...


# ─── 3. SchemaValidator interfaces ───────────────────────────────────────────

class TypeValidator(ABC):
    """
    Validates and optionally transforms a single field value.

    Registered at gateway initialisation as a named pair:
        custom_validators=[("my_type", MyTypeValidator())]

    Tool schemas reference validators by name:
        "x-ferrata-validator": "my_type"

    Or let Ferrata auto-match via can_handle() — but only if exactly
    one validator matches (AmbiguousTypeValidatorError otherwise).
    """

    @abstractmethod
    def can_handle(self, field_schema: dict[str, Any]) -> bool:
        """
        Return True if this validator handles fields with the given schema.
        Called once per field per tool at gateway startup to detect conflicts.

        Keep this specific — broad can_handle() implementations cause
        AmbiguousTypeValidatorError when multiple validators match.
        Use x-ferrata-validator for explicit assignment when ambiguity is possible.
        """
        ...

    @abstractmethod
    def validate(self, value: Any) -> tuple[bool, list[str]]:
        """
        Validate the given value.

        Returns (is_valid, error_messages):
          - (True, [])            value is valid, no transformation needed
          - (True, [])            value is valid (transform() will be called)
          - (False, ["message"])  value is invalid, errors go to LLM for self-correction

        Never throws an exception — return (False, [error]) instead.
        """
        ...

    @abstractmethod
    def transform(self, value: Any) -> Any:
        """
        Transform the value after successful validation.
        Only called if validate() returned (True, []).
        Return value unchanged if no transformation is needed.

        Example: USDateValidator transforms "12/31/2024" → "2024-12-31"
        """
        ...


class InputSanitizer(ABC):
    """
    Inspects coerced arguments for domain-specific threats or policy violations
    before the tool executes.

    No reference implementations are shipped — sanitization is domain-specific.
    Tool authors implement this for their own tools.

    Examples:
      - Block SQL injection patterns in query arguments
      - Validate that file paths don't traverse outside allowed directories
      - Reject contract IDs that don't match the tenant's portfolio
      - Check for prompt injection patterns in free-text fields
    """

    @abstractmethod
    async def sanitize(
        self,
        function_name: str,
        arguments: dict[str, Any],
    ) -> SanitizationResult:
        """
        Inspect arguments and return whether to allow or block execution.

        Return SanitizationResult(allowed=True) to permit.
        Return SanitizationResult(allowed=False, reason="...") to block.

        Must NOT throw an exception for sanitization failures —
        return allowed=False instead.
        Only throw for unexpected infrastructure failures.

        The reason is returned to the caller in a structured error —
        make it specific enough to debug but not expose internal details.
        """
        ...


# ─── 4. ExecutionSandbox interfaces ──────────────────────────────────────────

class PermissionChecker(ABC):
    """
    Checks whether a specific user/tenant is permitted to call a specific
    tool with specific arguments at this point in time.

    Important: denial reasons are logged internally and written to the audit
    record, but NEVER returned to the caller. The caller receives only a
    generic "permission denied" response — revealing which specific rule
    was violated would expose the permission structure.
    """

    @abstractmethod
    async def check(
        self,
        tenant_id: str,
        user_id: str | None,
        function_name: str,
        arguments: dict[str, Any],
    ) -> PermissionResult:
        """
        Return PermissionResult(allowed=True) to permit.
        Return PermissionResult(allowed=False, reason="...") to deny.

        Full coerced arguments are provided — enables argument-level
        permission checks (e.g. "user can read contracts but only their own").

        Must NOT throw an exception for permission failures — return
        allowed=False instead.
        Only throw for unexpected infrastructure failures
        (e.g. permission service unreachable).

        On exception: ExecutionSandbox blocks with
        SandboxError.PERMISSION_SERVICE_UNAVAILABLE.
        """
        ...


class AtomicCounter(ABC):
    """
    Thread-safe and process-safe counter used by RateLimitPolicy.

    "Atomic" means increment-and-read happens as a single indivisible
    operation — no race condition between reading and writing.
    Required for correctness in multi-instance deployments.

    Key format convention: "{strategy}:{identifier}:{window_start_epoch}"
    e.g. "tenant:biz_unit_a:1710000000"
    """

    @abstractmethod
    async def increment(self, key: str, ttl_seconds: int) -> int:
        """
        Atomically increment the counter for key and return the new value.
        Sets TTL on first increment — counter auto-expires after one window.
        Throws an exception on infrastructure failure.
        """
        ...

    @abstractmethod
    async def get(self, key: str) -> int:
        """
        Return current count for key without incrementing.
        Return 0 if key does not exist.
        Throws an exception on infrastructure failure.
        """
        ...


class ExecutionPolicy(ABC):
    """
    Governs whether a tool call is permitted to execute right now.

    Runs after PermissionChecker (which checks identity-based rules) —
    ExecutionPolicy checks operational rules: rate limits, time windows,
    downstream capacity constraints.

    Important: quota is NOT consumed on permission denial — ExecutionPolicy
    only runs when PermissionChecker returned allowed=True.
    """

    @abstractmethod
    async def evaluate(
        self,
        tenant_id: str,
        user_id: str | None,
        function_name: str,
        context: PolicyContext,
    ) -> PolicyResult:
        """
        Return PolicyResult(allowed=True) to permit execution.
        Return PolicyResult(allowed=False, reason="...", retry_after=N) to block.

        retry_after is in seconds (Convention C-4).
        reason IS returned to the caller (unlike PermissionResult.reason).

        Must NOT throw an exception for policy failures — return
        allowed=False instead.
        Only throw for infrastructure failures (counter backend unreachable).

        On exception: ExecutionSandbox blocks with
        SandboxError.POLICY_SERVICE_UNAVAILABLE.
        """
        ...


# ─── 5. RetryManager interfaces ───────────────────────────────────────────────

class RetryPolicy(ABC):
    """
    Decides whether to retry a failed tool call and with what delay.

    Hard rule: RetryPolicy is NEVER consulted for these statuses —
    they always escalate immediately:
        PERMISSION_DENIED, POLICY_BLOCKED, HTTP_4XX,
        CONNECTION_ERROR, TOOL_ERROR

    RetryManager enforces this — RetryPolicy implementations do not
    need to handle these cases but should not rely on that assumption.
    """

    @abstractmethod
    async def should_retry(
        self,
        attempt: int,
        result: FunctionResult,
    ) -> RetryDecision:
        """
        Called after every failed tool execution (except hard-escalate cases).

        attempt: current attempt number, 1-based (1 = first failure)
        result: classified FunctionResult from this attempt

        Return RetryDecision(should_retry=True, delay_seconds=N, reason="...")
        to retry after N seconds delay.
        Return RetryDecision(should_retry=False, delay_seconds=0, reason="...")
        to stop and escalate.

        Never throws an exception — if policy evaluation fails,
        RetryManager treats it as should_retry=False and escalates.
        delay_seconds is populated even on should_retry=False (for logging).
        """
        ...


class EscalationHandler(ABC):
    """
    Called when RetryManager gives up on a failed tool call.

    Escalation happens when:
      - RetryPolicy returns should_retry=False
      - Max attempts exhausted (hard stop at 10 regardless of policy)
      - A hard-escalate status is encountered

    Escalation is a side effect — the caller always receives a response
    regardless of what the handler does or whether it succeeds.
    """

    @abstractmethod
    async def handle(self, context: EscalationContext) -> None:
        """
        Handle a tool call that has permanently failed after all retries.

        context contains: tenant_id, user_id, tool_call, final_result,
        attempt_count, retry_decisions (full history), timestamps.

        Never throws an exception — escalation failures are logged but
        must never prevent the caller receiving a response.
        """
        ...


# ─── 6. UsageTracker interfaces ───────────────────────────────────────────────

class BudgetProvider(ABC):
    """
    Provides current budget / spending status for a tenant.

    Ferrata reads alert_level and acts on it:
      - NONE     → proceed normally
      - WARNING  → log + emit metric, proceed
      - CRITICAL → block the call before execution

    Ferrata never computes the alert level — that is entirely the client's
    business logic. The client computes it based on their own spend data
    and thresholds and returns it here.

    Failures are non-fatal: if get_budget_status() throws, Ferrata treats
    it as NONE (safe default) and logs a warning. A call must never be
    blocked solely because the budget service is unavailable.
    """

    @abstractmethod
    async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
        """
        Return current budget status for this tenant.
        Called before every tool execution (subject to cache TTL).

        Must NOT throw an exception for budget computation failures —
        return BudgetStatus(alert_level=AlertLevel.NONE) as safe default.
        Only throw for truly unexpected infrastructure failures.
        """
        ...


# ─── 7. AuditLogger interfaces ────────────────────────────────────────────────

class RedactionPolicy(ABC):
    """
    Redacts sensitive fields from an AuditRecord before any external write.

    Convention C-5 (unconditional redaction guarantee):
    RedactionPolicy.redact() ALWAYS runs before WAL write and OTel emit.
    There is no code path where an unredacted record reaches an external system.
    If redact() throws, AuditLogger BLOCKS the call — never emits unredacted data.

    Must be a pure function — never mutates the input record.
    Return a new AuditRecord with sensitive fields replaced.
    """

    @abstractmethod
    def redact(self, record: AuditRecord) -> AuditRecord:
        """
        Return a new redacted AuditRecord.
        Must not mutate the input record.

        Called synchronously before WAL write and before OTel emit.
        If this throws: AuditLogger BLOCKS the call and returns an error.
        Never throws — return a partially-redacted record if full redaction
        fails, but throwing will block the tool call entirely.
        """
        ...


class AuditWAL(ABC):
    """
    Write-ahead log for audit records.

    Guarantees that if a tool executed, an audit record exists —
    even if the process crashes immediately after execution.

    Lifecycle per tool call:
      before_call:  write(partial_record)  → returns wal_id  [BLOCKS if fails]
      after_call:   update(wal_id, ...)    → fire and forget  [non-fatal]
      after_emit:   mark_shipped(wal_id)   → fire and forget  [non-fatal]

    On gateway startup: get_unshipped() → replay → mark_shipped()
    """

    @abstractmethod
    async def write(self, record: AuditRecord) -> str:
        """
        Durably write a redacted (partial) audit record before tool execution.
        Return a WAL entry ID — stored on CallContext._wal_id.

        THROWS an exception on write failure — this is intentional.
        AuditLogger will BLOCK the tool call if WAL write fails.
        We cannot execute a tool we cannot audit.
        """
        ...

    @abstractmethod
    async def update(
        self,
        wal_id: str,
        outcome: str,
        result: FunctionResult,
        completed_at: datetime,
    ) -> None:
        """
        Update the WAL entry with execution outcome after tool completes.
        Fire and forget — failure logged but not fatal.
        If this fails, WAL entry remains unshipped and will be replayed
        on next gateway startup.
        """
        ...

    @abstractmethod
    async def mark_shipped(self, wal_id: str) -> None:
        """
        Mark WAL entry as successfully emitted to OTel.
        Fire and forget — failure logged but not fatal.
        If this fails, the entry will be replayed on next startup —
        duplicate OTel emission is possible and acceptable.
        """
        ...

    @abstractmethod
    async def get_unshipped(self) -> list[tuple[str, AuditRecord]]:
        """
        Return all WAL entries not yet marked as shipped.
        Called at gateway startup for crash recovery replay.
        Returns list of (wal_id, record) tuples.
        """
        ...
