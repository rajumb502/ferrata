"""
Ferrata — Plugin 1: TenantIsolation

The gatekeeper at the front of the pipeline.

Responsibilities (exactly two):
  1. Confirm a tenant_id is present on the request.
  2. Scope the visible tool set to only the tools that tenant is permitted to see.

Everything downstream operates on the already-scoped tool set.
No other plugin needs to think about tenant boundaries.

Spec reference: Document 2 (Plugin Spec), Section 1.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Any

from ferrata.core.enums import IsolationError
from ferrata.core.models import (
    CallContext,
    CallResult,
    PluginDecision,
    RequestOptions,
    ToolCall,
)
from ferrata.plugins.defaults import InMemoryEmbeddingCache, NoAuthenticator
from ferrata.plugins.interfaces import RequestAuthenticator, TenantToolRepository

logger = logging.getLogger(__name__)


class IsolationRejected(Exception):
    """
    Raised internally when TenantIsolation decides to reject a request.
    Caught by the gateway — never propagates to the caller directly.
    Caller receives a structured error response.
    """

    def __init__(self, error: IsolationError, detail: str) -> None:
        self.error = error
        self.detail = detail
        super().__init__(f"[{error.value}] {detail}")


class TenantIsolation:
    """
    Plugin 1: TenantIsolation

    Runs first — hard requirement. No other plugin executes before
    tenant scope is established.

    Usage:
        plugin = TenantIsolation(
            repository=my_repo,
            authenticator=JWTAuthenticator(...),  # optional
            cache_ttl_seconds=300,
            default_tenant_id=None,
        )
    """

    def __init__(
        self,
        repository: TenantToolRepository,
        authenticator: RequestAuthenticator | None = None,
        cache_ttl_seconds: int = 300,
        default_tenant_id: str | None = None,
    ) -> None:
        """
        repository:         Required. Provides tenant-scoped tool lists.
        authenticator:      Optional. If None, tenant_id is trusted as-is (NoAuthenticator).
                            Must be a conscious decision — document it in your gateway config.
        cache_ttl_seconds:  Tool list cache TTL. Default 300s (5 minutes).
                            Set to 0 to disable caching.
        default_tenant_id:  For single-tenant deployments. Requests without a
                            tenant_id use this value instead of being rejected.
                            When set, the mandatory tenant_id requirement is relaxed.
        """
        if repository is None:
            raise ValueError("TenantIsolation requires a TenantToolRepository")

        self._repository = repository
        self._authenticator = authenticator or NoAuthenticator()
        self._cache_ttl_seconds = cache_ttl_seconds
        self._default_tenant_id = default_tenant_id

        # In-process tool list cache: tenant_id → (tools, cached_at_epoch)
        self._cache: dict[str, tuple[list, float]] = {}

        if authenticator is None:
            logger.info(
                "TenantIsolation: no RequestAuthenticator configured — "
                "tenant_id will be trusted as-is. "
                "Ensure this is a conscious decision for your deployment."
            )

    # ─── Public API ──────────────────────────────────────────────────────────

    async def before_call(
        self,
        tenant_id: str | None,
        user_id: str | None,
        request_id: str | None,
        message: str,
        tool_call: ToolCall,
        options: RequestOptions | None,
        headers: dict[str, str] | None,
    ) -> CallContext:
        """
        Execute TenantIsolation checks and return a populated CallContext.

        Raises IsolationRejected if the request cannot proceed.
        The gateway catches IsolationRejected and returns a structured error.

        Steps (from spec Section 1.7):
          1. Resolve tenant_id (or use default / reject)
          2. Authenticate (if authenticator configured)
          3. Fetch scoped tool list
          4. Build and return CallContext
        """
        started_at = time.monotonic()

        # ── Step 1: Resolve tenant_id ────────────────────────────────────────
        resolved_tenant_id = tenant_id or self._default_tenant_id
        if not resolved_tenant_id:
            raise IsolationRejected(
                IsolationError.MISSING_TENANT_ID,
                "tenant_id is required but was absent and no default_tenant_id is configured.",
            )

        # ── Step 2: Authenticate ─────────────────────────────────────────────
        try:
            authenticated = await self._authenticator.authenticate(
                resolved_tenant_id,
                headers or {},
            )
        except Exception as exc:
            logger.error(
                "TenantIsolation: auth service unavailable for tenant %s: %s",
                resolved_tenant_id, exc,
            )
            raise IsolationRejected(
                IsolationError.AUTH_SERVICE_UNAVAILABLE,
                f"Authentication service unavailable: {type(exc).__name__}",
            ) from exc

        if not authenticated:
            # Do not reveal whether the tenant exists — generic message only
            raise IsolationRejected(
                IsolationError.AUTHENTICATION_FAILED,
                "Authentication failed.",
            )

        # ── Step 3: Fetch scoped tool list ───────────────────────────────────
        try:
            tools = await self._get_tools_cached(resolved_tenant_id)
        except Exception as exc:
            logger.error(
                "TenantIsolation: repository unavailable for tenant %s: %s",
                resolved_tenant_id, exc,
            )
            raise IsolationRejected(
                IsolationError.REPOSITORY_UNAVAILABLE,
                f"Tool repository unavailable: {type(exc).__name__}",
            ) from exc

        # Empty tool set is NOT an error — security property:
        # unknown tenant and tenant-with-no-tools are indistinguishable.
        # SemanticRouter will return empty selection; caller gets structured empty result.

        # ── Step 4: Build CallContext ─────────────────────────────────────────
        latency_ms = (time.monotonic() - started_at) * 1000

        resolved_request_id = request_id or str(uuid.uuid4())
        routing_context = options.routing_context if options else None

        ctx = CallContext(
            tenant_id=resolved_tenant_id,
            user_id=user_id,
            request_id=resolved_request_id,
            message=message,
            tool_call=tool_call,
            options=options or RequestOptions(),
            routing_context=routing_context,
        )

        # Populate once-set field — this is the only place all_tenant_tools is ever set
        ctx.all_tenant_tools = tools

        ctx.append_decision(PluginDecision(
            plugin_name="TenantIsolation",
            action="SCOPED",
            detail=f"{len(tools)} tool(s) scoped for tenant '{resolved_tenant_id}'.",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        logger.debug(
            "TenantIsolation: scoped %d tool(s) for tenant '%s' (request %s)",
            len(tools), resolved_tenant_id, resolved_request_id,
        )

        return ctx

    def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """
        Passthrough — TenantIsolation has no after_call work.
        Returns result unchanged.
        """
        return result

    def invalidate_cache(self, tenant_id: str) -> None:
        """
        Immediately invalidate the cached tool list for a tenant.
        Called by the Admin API when tools are registered or deactivated.
        """
        if tenant_id in self._cache:
            del self._cache[tenant_id]
            logger.debug("TenantIsolation: cache invalidated for tenant '%s'", tenant_id)

    def invalidate_all_caches(self) -> None:
        """Invalidate all cached tool lists. Useful after bulk tool changes."""
        count = len(self._cache)
        self._cache.clear()
        logger.debug("TenantIsolation: all caches invalidated (%d entries cleared)", count)

    # ─── Internal ────────────────────────────────────────────────────────────

    async def _get_tools_cached(self, tenant_id: str) -> list:
        """
        Return the tenant's tool list, using in-process cache with TTL.

        Cache behaviour (from spec Section 1.10):
          - Cache hit and not expired  → return cached list, skip repository
          - Cache miss or expired      → call repository, cache result
          - Empty list IS cached       → avoids hammering repository for unknown tenants
          - TTL=0                      → caching disabled, always calls repository
        """
        if self._cache_ttl_seconds > 0:
            cached = self._cache.get(tenant_id)
            if cached is not None:
                tools, cached_at = cached
                age_seconds = time.monotonic() - cached_at
                if age_seconds < self._cache_ttl_seconds:
                    logger.debug(
                        "TenantIsolation: cache hit for tenant '%s' (age %.1fs)",
                        tenant_id, age_seconds,
                    )
                    return tools

        # Cache miss or TTL=0 — call repository
        tools = await self._repository.get_tools_for_tenant(tenant_id)

        if self._cache_ttl_seconds > 0:
            self._cache[tenant_id] = (tools, time.monotonic())

        return tools
