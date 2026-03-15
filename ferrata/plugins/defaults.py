"""
Ferrata — Reference Implementations

The default implementations that ship with Ferrata.
These require no external dependencies and work out of the box.

Organised by interface:
  - NoAuthenticator          (RequestAuthenticator)
  - InMemoryTenantToolRepository  (TenantToolRepository)
  - InMemoryEmbeddingCache   (EmbeddingCache)
  - AllowAllChecker          (PermissionChecker)
  - NoOpPolicy               (ExecutionPolicy)
  - ModelCorrectionOnlyPolicy (RetryPolicy)
  - StandardRetryPolicy       (RetryPolicy)
  - LogAndFailEscalation      (EscalationHandler)
  - NoBudgetProvider          (BudgetProvider)
  - NoRedactionPolicy         (RedactionPolicy)
  - NoWAL                     (AuditWAL)
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from collections import defaultdict
from datetime import datetime
from typing import Any

from ferrata.core.enums import AlertLevel, FunctionResultStatus, HARD_ESCALATE_STATUSES
from ferrata.core.models import (
    AuditRecord,
    BudgetStatus,
    EscalationContext,
    FunctionResult,
    PermissionResult,
    PolicyContext,
    PolicyResult,
    RetryConfig,
    RetryDecision,
    SanitizationResult,
    ToolDefinition,
    VectorSearchResult,
)
from ferrata.plugins.interfaces import (
    AuditWAL,
    BudgetProvider,
    EmbeddingCache,
    EscalationHandler,
    ExecutionPolicy,
    PermissionChecker,
    RedactionPolicy,
    RequestAuthenticator,
    RetryPolicy,
    TenantToolRepository,
)

logger = logging.getLogger(__name__)


# ─── TenantIsolation defaults ─────────────────────────────────────────────────

class NoAuthenticator(RequestAuthenticator):
    """
    Default RequestAuthenticator — always returns True.
    tenant_id is trusted as-is with no verification.

    Suitable for: single-tenant deployments, internal services,
    development environments, or systems where auth is handled
    by an upstream proxy (API gateway, service mesh).

    If you use this in production, document it explicitly —
    it is a conscious decision, not an oversight.
    """

    async def authenticate(self, tenant_id: str, headers: dict[str, str]) -> bool:
        return True


class InMemoryTenantToolRepository(TenantToolRepository):
    """
    In-memory TenantToolRepository for development and testing.
    Tools and tenant mappings are registered in code at startup.
    No persistence — all data is lost on restart.

    Usage:
        repo = InMemoryTenantToolRepository()
        repo.register_tool(my_tool, tenant_ids=["biz_unit_a", "biz_unit_b"])
        repo.grant_all_tools("internal_ops")  # wildcard access
    """

    def __init__(self) -> None:
        # tool_id → ToolDefinition
        self._tools: dict[str, ToolDefinition] = {}
        # tenant_id → set of tool_ids
        self._tenant_tools: dict[str, set[str]] = defaultdict(set)
        # tenant_ids with wildcard access to all tools
        self._wildcard_tenants: set[str] = set()

    def register_tool(
        self,
        tool: ToolDefinition,
        tenant_ids: list[str] | None = None,
    ) -> None:
        """
        Register a tool. Optionally grant access to specific tenants.
        tenant_ids=None registers the tool but grants access to nobody yet.
        """
        self._tools[tool.tool_id] = tool
        for tid in (tenant_ids or []):
            self._tenant_tools[tid].add(tool.tool_id)

    def grant_all_tools(self, tenant_id: str) -> None:
        """
        Grant tenant access to ALL currently and future-registered tools.
        Equivalent to wildcard "*" in FileTenantToolRepository.
        """
        self._wildcard_tenants.add(tenant_id)

    async def get_tools_for_tenant(self, tenant_id: str) -> list[ToolDefinition]:
        if tenant_id in self._wildcard_tenants:
            return [t for t in self._tools.values() if t.is_active]

        tool_ids = self._tenant_tools.get(tenant_id, set())
        return [
            self._tools[tid]
            for tid in tool_ids
            if tid in self._tools and self._tools[tid].is_active
        ]


# ─── SemanticRouter defaults ──────────────────────────────────────────────────

class InMemoryEmbeddingCache(EmbeddingCache):
    """
    Process-local in-memory embedding cache.
    Lost on restart. Default for development.

    For production persistent servers: use RedisEmbeddingCache.
    For serverless: use UpstashEmbeddingCache or pair with SnapshotBackend.
    """

    def __init__(self) -> None:
        # (tool_id, version) → embedding vector
        self._cache: dict[tuple[str, int], list[float]] = {}
        self._version_hash: str | None = None

    async def get(self, tool_id: str, version: int) -> list[float] | None:
        return self._cache.get((tool_id, version))

    async def set(self, tool_id: str, version: int, embedding: list[float]) -> None:
        self._cache[(tool_id, version)] = embedding

    async def get_version_hash(self) -> str | None:
        return self._version_hash

    def set_version_hash(self, version_hash: str) -> None:
        """Called by SemanticRouter after loading or computing embeddings."""
        self._version_hash = version_hash


# ─── ExecutionSandbox defaults ────────────────────────────────────────────────

class AllowAllChecker(PermissionChecker):
    """
    Default PermissionChecker — always allows all calls.

    Suitable for: development, single-tenant deployments where all
    tenants can call all their scoped tools, or systems where
    permissions are enforced upstream.

    Replace with StaticRBACChecker or a custom implementation
    for multi-tenant production deployments.
    """

    async def check(
        self,
        tenant_id: str,
        user_id: str | None,
        function_name: str,
        arguments: dict[str, Any],
    ) -> PermissionResult:
        return PermissionResult(allowed=True)


class NoOpPolicy(ExecutionPolicy):
    """
    Default ExecutionPolicy — always allows all calls with no rate limiting.

    Replace with RateLimitPolicy or TimeWindowPolicy for production
    deployments that need to enforce usage limits.
    """

    async def evaluate(
        self,
        tenant_id: str,
        user_id: str | None,
        function_name: str,
        context: PolicyContext,
    ) -> PolicyResult:
        return PolicyResult(allowed=True)


# ─── RetryManager implementations ────────────────────────────────────────────

class ModelCorrectionOnlyPolicy(RetryPolicy):
    """
    Default RetryPolicy — retries only VALIDATION_ERROR to enable LLM self-correction.
    All other failures escalate immediately.

    This is the safest default because:
    - Validation errors are safe to retry (no side effects — tool never ran)
    - Infrastructure failures (5xx, 429, timeout) require careful handling
      that depends on your specific downstream APIs
    - Using StandardRetryPolicy for unknown APIs risks hammering a failing service

    Switch to StandardRetryPolicy when you understand your downstream APIs'
    retry characteristics.
    """

    def __init__(self, max_attempts: int = 3) -> None:
        """
        max_attempts: total attempts including original (not just retries).
        Default 3 = 1 original + 2 retries for model self-correction.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    async def should_retry(self, attempt: int, result: FunctionResult) -> RetryDecision:
        # Hard-escalate statuses are enforced by RetryManager before calling us,
        # but we handle them correctly here too for safety.
        if result.status in HARD_ESCALATE_STATUSES:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=f"{result.status.value} — hard escalate, never retry",
            )

        if result.status != FunctionResultStatus.VALIDATION_ERROR:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=(
                    f"{result.status.value} — ModelCorrectionOnlyPolicy does not retry "
                    f"infrastructure failures. Use StandardRetryPolicy for retry on {result.status.value}."
                ),
            )

        if attempt >= self.max_attempts:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=f"Max attempts reached ({self.max_attempts}). Escalating.",
            )

        return RetryDecision(
            should_retry=True,
            delay_seconds=0.0,  # no delay — model self-correction is fast
            reason=f"VALIDATION_ERROR on attempt {attempt}. Retrying for LLM self-correction.",
        )


class StandardRetryPolicy(RetryPolicy):
    """
    Configurable RetryPolicy with per-failure-type RetryConfig.
    Uses exponential backoff with jitter by default.

    Opt-in — not the default. Configure explicitly for your downstream APIs.

    Example:
        StandardRetryPolicy(
            on_http_5xx=RetryConfig(
                max_attempts=3, base_delay=2.0, backoff_factor=2.0, max_delay=30.0
            ),
            on_http_429=RetryConfig(
                max_attempts=3, respect_retry_after=True
            ),
        )
    """

    def __init__(
        self,
        on_validation_error: RetryConfig | None = None,
        on_timeout_downstream: RetryConfig | None = None,
        on_timeout_ferrata: RetryConfig | None = None,
        on_http_5xx: RetryConfig | None = None,
        on_http_429: RetryConfig | None = None,
        on_connection_error: RetryConfig | None = None,
    ) -> None:
        # Default configs match the spec's recommended values
        self._configs: dict[FunctionResultStatus, RetryConfig] = {
            FunctionResultStatus.VALIDATION_ERROR: (
                on_validation_error or RetryConfig(max_attempts=3, base_delay=0.0)
            ),
            FunctionResultStatus.TIMEOUT_DOWNSTREAM: (
                on_timeout_downstream or RetryConfig(
                    max_attempts=2, base_delay=5.0, backoff_factor=1.5, jitter=True
                )
            ),
            FunctionResultStatus.TIMEOUT_FERRATA: (
                on_timeout_ferrata or RetryConfig(max_attempts=1)  # never retry by default
            ),
            FunctionResultStatus.HTTP_5XX: (
                on_http_5xx or RetryConfig(
                    max_attempts=3, base_delay=2.0, backoff_factor=2.0,
                    max_delay=30.0, jitter=True
                )
            ),
            FunctionResultStatus.HTTP_429: (
                on_http_429 or RetryConfig(
                    max_attempts=3, base_delay=1.0, backoff_factor=2.0,
                    max_delay=60.0, jitter=True, respect_retry_after=True
                )
            ),
            FunctionResultStatus.CONNECTION_ERROR: (
                on_connection_error or RetryConfig(max_attempts=1)  # never retry by default
            ),
        }

    async def should_retry(self, attempt: int, result: FunctionResult) -> RetryDecision:
        # Hard-escalate statuses are handled by RetryManager before calling us
        if result.status in HARD_ESCALATE_STATUSES:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=f"{result.status.value} — hard escalate",
            )

        config = self._configs.get(result.status)
        if config is None:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=f"No RetryConfig for status {result.status.value}. Escalating.",
            )

        if attempt >= config.max_attempts:
            return RetryDecision(
                should_retry=False,
                delay_seconds=0.0,
                reason=(
                    f"{result.status.value} — max attempts ({config.max_attempts}) reached. "
                    f"Escalating."
                ),
            )

        delay = config.compute_delay(attempt, result.retry_after)
        return RetryDecision(
            should_retry=True,
            delay_seconds=delay,
            reason=(
                f"{result.status.value} on attempt {attempt}. "
                f"Retrying after {delay:.1f}s."
            ),
        )


# ─── EscalationHandler implementations ───────────────────────────────────────

class LogAndFailEscalation(EscalationHandler):
    """
    Default EscalationHandler — logs the failure and does nothing else.
    The caller receives the final FunctionResult regardless.

    Replace with WebhookEscalation, PagerDutyEscalation, or a custom
    implementation to trigger alerts in your incident management system.
    """

    async def handle(self, context: EscalationContext) -> None:
        logger.error(
            "Tool call escalated after %d attempt(s): [%s] %s — %s",
            context.attempt_count,
            context.tenant_id,
            context.tool_call.name,
            context.final_result.status.value,
            extra={
                "request_id": context.request_id,
                "tenant_id": context.tenant_id,
                "user_id": context.user_id,
                "function_name": context.tool_call.name,
                "final_status": context.final_result.status.value,
                "attempt_count": context.attempt_count,
                "error_message": context.final_result.error_message,
            },
        )


# ─── UsageTracker defaults ────────────────────────────────────────────────────

class NoBudgetProvider(BudgetProvider):
    """
    Default BudgetProvider — always returns NONE alert level.
    No budget enforcement — all calls proceed unconditionally.

    Replace with DefaultBudgetProvider or a custom implementation
    to enforce spending limits per tenant.
    """

    async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
        return BudgetStatus(alert_level=AlertLevel.NONE)


# ─── AuditLogger defaults ─────────────────────────────────────────────────────

class NoRedactionPolicy(RedactionPolicy):
    """
    Default RedactionPolicy — passes records through unredacted.

    Forces a conscious decision about redaction — logs a startup WARNING
    if used in a non-development environment.

    If your tools handle sensitive data (PII, PHI, financial data,
    credentials), configure a BlocklistRedactionPolicy or a custom
    RedactionPolicy before deploying to production.
    """

    _warned = False

    def __init__(self, suppress_warning: bool = False) -> None:
        """
        suppress_warning=True for development environments where you
        intentionally want no redaction with no warning noise.
        """
        self._suppress_warning = suppress_warning

    def warn_if_needed(self) -> None:
        """Called by AuditLogger at gateway startup."""
        if not self._suppress_warning and not NoRedactionPolicy._warned:
            warnings.warn(
                "\nNoRedactionPolicy configured — all tool arguments and results "
                "will be written to the audit log unredacted.\n"
                "If your tools handle sensitive data (PII, PHI, financial data, "
                "credentials), configure a RedactionPolicy before deploying to production.",
                UserWarning,
                stacklevel=3,
            )
            NoRedactionPolicy._warned = True

    def redact(self, record: AuditRecord) -> AuditRecord:
        # Pure passthrough — returns the record unchanged
        # This is intentional — no redaction is applied
        return record


class NoWAL(AuditWAL):
    """
    In-memory WAL with no persistence — for development only.

    Records are stored in memory and lost on restart.
    NOT suitable for production — logs a startup WARNING.

    For production:
      Persistent server  → SQLiteAuditWAL or PostgresAuditWAL
      Serverless (Lambda) → DynamoDBWAL or PostgresAuditWAL
    """

    _warned = False

    def __init__(self) -> None:
        # wal_id → (record, shipped)
        self._entries: dict[str, tuple[AuditRecord, bool]] = {}
        self._counter = 0

    def warn_if_needed(self) -> None:
        """Called by AuditLogger at gateway startup."""
        if not NoWAL._warned:
            warnings.warn(
                "\nNoWAL configured — audit records have no crash durability.\n"
                "Acceptable for development only. For production:\n"
                "  Persistent server: use SQLiteAuditWAL or PostgresAuditWAL\n"
                "  Serverless:        use DynamoDBWAL or PostgresAuditWAL",
                UserWarning,
                stacklevel=3,
            )
            NoWAL._warned = True

    async def write(self, record: AuditRecord) -> str:
        self._counter += 1
        wal_id = f"nowal-{self._counter}"
        self._entries[wal_id] = (record, False)
        return wal_id

    async def update(
        self,
        wal_id: str,
        outcome: str,
        result: FunctionResult,
        completed_at: datetime,
    ) -> None:
        if wal_id not in self._entries:
            logger.warning("NoWAL.update: unknown wal_id %s", wal_id)
            return
        record, shipped = self._entries[wal_id]
        record.outcome = outcome
        record.completed_at = completed_at
        self._entries[wal_id] = (record, shipped)

    async def mark_shipped(self, wal_id: str) -> None:
        if wal_id in self._entries:
            record, _ = self._entries[wal_id]
            self._entries[wal_id] = (record, True)

    async def get_unshipped(self) -> list[tuple[str, AuditRecord]]:
        return [
            (wal_id, record)
            for wal_id, (record, shipped) in self._entries.items()
            if not shipped
        ]
