"""
ferrata/core/__init__.py

Ferrata Core — Data models, enums, and exceptions.
"""

from ferrata.core.enums import (
    AlertLevel,
    AuditError,
    ConfigurationError,
    FunctionResultStatus,
    HARD_ESCALATE_STATUSES,
    IsolationError,
    RouterError,
    SandboxError,
    ValidationError,
)

from ferrata.core.exceptions import (
    AmbiguousTypeValidatorError,
    EmbeddingModelMismatchError,
    FerrataConfigurationError,
    FerrataError,
    PipelineStateError,
    PipelineOrderViolationError,
    RedactionFailedError,
    ValidatorNotFoundError,
    WALWriteFailedError,
)

from ferrata.core.models import (
    AuditRecord,
    BudgetStatus,
    CallContext,
    CallResult,
    EmbeddingSnapshot,
    EscalationContext,
    ExecutionContext,
    FunctionResult,
    PermissionResult,
    PluginDecision,
    PolicyContext,
    PolicyResult,
    RankedTool,
    RateLimit,
    RequestOptions,
    RetryConfig,
    RetryDecision,
    SanitizationResult,
    TenantIdentity,
    ToolCall,
    ToolDefinition,
    VectorSearchResult,
)

__all__ = [
    # Enums
    "AlertLevel",
    "AuditError",
    "ConfigurationError",
    "FunctionResultStatus",
    "HARD_ESCALATE_STATUSES",
    "IsolationError",
    "RouterError",
    "SandboxError",
    "ValidationError",
    # Exceptions
    "AmbiguousTypeValidatorError",
    "EmbeddingModelMismatchError",
    "FerrataConfigurationError",
    "FerrataError",
    "PipelineOrderViolationError",
    "PipelineStateError",
    "RedactionFailedError",
    "ValidatorNotFoundError",
    "WALWriteFailedError",
    # Models
    "AuditRecord",
    "BudgetStatus",
    "CallContext",
    "CallResult",
    "EmbeddingSnapshot",
    "EscalationContext",
    "ExecutionContext",
    "FunctionResult",
    "PermissionResult",
    "PluginDecision",
    "PolicyContext",
    "PolicyResult",
    "RankedTool",
    "RateLimit",
    "RequestOptions",
    "RetryConfig",
    "RetryDecision",
    "SanitizationResult",
    "TenantIdentity",
    "ToolCall",
    "ToolDefinition",
    "VectorSearchResult",
]
