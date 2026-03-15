"""
Ferrata — Core Enumerations

All status and error enums used across the pipeline.
Defined here to avoid circular imports.
"""

from enum import Enum


# ─── FunctionResult Status ──────────────────────────────────────────────────

class FunctionResultStatus(Enum):
    """Classified outcome of a single tool execution attempt."""

    # Success
    SUCCESS = "SUCCESS"
    """Tool returned normally. raw_result is populated."""

    # Validation
    VALIDATION_ERROR = "VALIDATION_ERROR"
    """
    SchemaValidator rejected arguments. Structured error returned to LLM.
    Self-correction candidate — RetryPolicy consulted.
    """

    # Timeouts
    TIMEOUT_FERRATA = "TIMEOUT_FERRATA"
    """
    Ferrata's asyncio.wait_for() fired. Tool may still be running downstream.
    Retry with caution — possible duplicate execution.
    """

    TIMEOUT_DOWNSTREAM = "TIMEOUT_DOWNSTREAM"
    """
    Downstream returned HTTP 408 or 504. Tool acknowledged failure.
    Safer to retry after delay.
    """

    # HTTP errors
    HTTP_5XX = "HTTP_5XX"
    """Downstream server error (5xx excluding 504). Possibly transient. RetryPolicy consulted."""

    HTTP_429 = "HTTP_429"
    """
    Downstream rate limit. retry_after populated if Retry-After header present.
    RetryPolicy consulted — respect_retry_after recommended.
    """

    HTTP_4XX = "HTTP_4XX"
    """
    Downstream client error (4xx excluding 429). Permanent.
    Hard rule: never retry. Always escalate.
    """

    # Infrastructure
    CONNECTION_ERROR = "CONNECTION_ERROR"
    """
    Connection dropped, DNS failure, TLS error etc.
    Hard rule: never retry. Always escalate.
    """

    # Governance blocks
    PERMISSION_DENIED = "PERMISSION_DENIED"
    """
    ExecutionSandbox — PermissionChecker returned allowed=False.
    Hard rule: never retry. Always escalate. Reason logged internally only.
    """

    POLICY_BLOCKED = "POLICY_BLOCKED"
    """
    ExecutionSandbox — ExecutionPolicy blocked (rate limit or time window).
    Hard rule: never retry. Always escalate.
    """

    # Tool errors
    TOOL_ERROR = "TOOL_ERROR"
    """
    Tool function threw an unhandled Python exception.
    Hard rule: never retry. Always escalate. Full traceback logged.
    """


# Statuses where RetryPolicy is NEVER consulted — always escalate immediately
HARD_ESCALATE_STATUSES: frozenset[FunctionResultStatus] = frozenset({
    FunctionResultStatus.HTTP_4XX,
    FunctionResultStatus.CONNECTION_ERROR,
    FunctionResultStatus.PERMISSION_DENIED,
    FunctionResultStatus.POLICY_BLOCKED,
    FunctionResultStatus.TOOL_ERROR,
})


# ─── Alert Level ────────────────────────────────────────────────────────────

class AlertLevel(Enum):
    """Budget alert level returned by BudgetProvider."""

    NONE = "NONE"
    """Normal operation. No action taken by Ferrata."""

    WARNING = "WARNING"
    """
    Budget approaching limit. Ferrata logs warning and emits
    ferrata.budget.alert_level gauge metric. Call proceeds.
    """

    CRITICAL = "CRITICAL"
    """
    Budget limit reached or exceeded. Ferrata BLOCKS the call
    before tool execution. Returns structured error to caller.
    Client owns all alerting and business rules that produce this level.
    """


# ─── Isolation Errors ────────────────────────────────────────────────────────

class IsolationError(Enum):
    """Error codes produced by TenantIsolation."""

    MISSING_TENANT_ID = "MISSING_TENANT_ID"
    """No tenant_id on request, no default_tenant_id configured."""

    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    """RequestAuthenticator.authenticate() returned False."""

    AUTH_SERVICE_UNAVAILABLE = "AUTH_SERVICE_UNAVAILABLE"
    """RequestAuthenticator.authenticate() threw an infrastructure exception."""

    REPOSITORY_UNAVAILABLE = "REPOSITORY_UNAVAILABLE"
    """TenantToolRepository.get_tools_for_tenant() threw an infrastructure exception."""


# ─── Router Errors ───────────────────────────────────────────────────────────

class RouterError(Enum):
    """Error codes produced by SemanticRouter."""

    EMBEDDING_FAILED = "EMBEDDING_FAILED"
    """EmbeddingBackend.embed() threw an exception. Pipeline stops."""

    VECTOR_STORE_UNAVAILABLE = "VECTOR_STORE_UNAVAILABLE"
    """VectorStoreBackend.query() threw an exception and no fallback available. Pipeline stops."""


# ─── Validation Errors ───────────────────────────────────────────────────────

class ValidationError(Enum):
    """Error codes produced by SchemaValidator."""

    TOOL_NOT_IN_CONTEXT = "TOOL_NOT_IN_CONTEXT"
    """
    LLM called a tool not present in selected_tools.
    Possible prompt injection or router misconfiguration. Logged as warning.
    """

    INPUT_TOO_LARGE = "INPUT_TOO_LARGE"
    """Serialised arguments exceed effective max_input_size_kb."""

    VALIDATION_FAILED = "VALIDATION_FAILED"
    """
    One or more fields invalid, coercion not possible.
    Structured error returned to LLM — does NOT throw exception.
    """

    OUTPUT_TYPE_VIOLATION = "OUTPUT_TYPE_VIOLATION"
    """Tool returned bytes, class instance, or other disallowed type. Non-fatal."""


# ─── Sandbox Errors ──────────────────────────────────────────────────────────

class SandboxError(Enum):
    """Error codes produced by ExecutionSandbox."""

    # Sanitization
    INPUT_TOO_LARGE = "INPUT_TOO_LARGE"
    NULL_REQUIRED_FIELD = "NULL_REQUIRED_FIELD"
    SANITIZATION_FAILED = "SANITIZATION_FAILED"

    # Permission
    PERMISSION_DENIED = "PERMISSION_DENIED"
    PERMISSION_SERVICE_UNAVAILABLE = "PERMISSION_SERVICE_UNAVAILABLE"

    # Policy
    RATE_LIMITED = "RATE_LIMITED"
    OUTSIDE_TIME_WINDOW = "OUTSIDE_TIME_WINDOW"
    DOWNSTREAM_RATE_LIMIT = "DOWNSTREAM_RATE_LIMIT"
    POLICY_SERVICE_UNAVAILABLE = "POLICY_SERVICE_UNAVAILABLE"


# ─── Audit Errors ────────────────────────────────────────────────────────────

class AuditError(Enum):
    """Error codes produced by AuditLogger."""

    REDACTION_FAILED = "REDACTION_FAILED"
    """
    RedactionPolicy.redact() threw an exception.
    BLOCKS the call — never emit unredacted record.
    """

    WAL_WRITE_FAILED = "WAL_WRITE_FAILED"
    """
    AuditWAL.write() threw an exception.
    BLOCKS the call — cannot execute a tool we cannot audit.
    """


# ─── Configuration Errors ────────────────────────────────────────────────────

class ConfigurationError(Enum):
    """Error codes thrown at gateway startup for misconfiguration."""

    EMBEDDING_MODEL_MISMATCH = "EMBEDDING_MODEL_MISMATCH"
    """
    EmbeddingBackend.model_id differs from model_id stored in tool embeddings.
    Gateway startup fails. Run: ferrata embed --force to re-embed all tools.
    """

    VALIDATOR_NOT_FOUND = "VALIDATOR_NOT_FOUND"
    """
    x-ferrata-validator references a name not registered at gateway init.
    Gateway startup fails.
    """

    AMBIGUOUS_TYPE_VALIDATOR = "AMBIGUOUS_TYPE_VALIDATOR"
    """
    Two or more registered validators returned can_handle=True for the same field.
    Gateway startup fails. Resolve by declaring x-ferrata-validator explicitly.
    """

    PIPELINE_ORDER_VIOLATION = "PIPELINE_ORDER_VIOLATION"
    """
    Plugin registered in invalid order.
    Gateway startup fails.
    """
