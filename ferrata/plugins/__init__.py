"""
Ferrata Plugins — Abstract interfaces and reference implementations.
"""

from ferrata.plugins.interfaces import (
    AtomicCounter,
    AuditWAL,
    BudgetProvider,
    EmbeddingBackend,
    EmbeddingCache,
    EscalationHandler,
    ExecutionPolicy,
    InputSanitizer,
    PermissionChecker,
    RedactionPolicy,
    RequestAuthenticator,
    RetryPolicy,
    SnapshotBackend,
    TenantToolRepository,
    TypeValidator,
    VectorStoreBackend,
)

from ferrata.plugins.tenant_isolation import TenantIsolation, IsolationRejected
from ferrata.plugins.embedders import LocalEmbedder

__all__ = [
    # Interfaces
    "AtomicCounter",
    "AuditWAL",
    "BudgetProvider",
    "EmbeddingBackend",
    "EmbeddingCache",
    "EscalationHandler",
    "ExecutionPolicy",
    "InputSanitizer",
    "PermissionChecker",
    "RedactionPolicy",
    "RequestAuthenticator",
    "RetryPolicy",
    "SnapshotBackend",
    "TenantToolRepository",
    "TypeValidator",
    "VectorStoreBackend",
    # Plugins
    "IsolationRejected",
    "TenantIsolation",
    # Embedders
    "LocalEmbedder",
]
