"""
ferrata/plugins/usage_tracker.py

Ferrata — Plugin 6: UsageTracker

Observes every tool call and emits structured telemetry via OpenTelemetry.
Also performs budget checking in before_call — the one case where an
"observer" plugin can block the pipeline (CRITICAL budget level).

OTel dependency is optional — if no tracer/meter is configured, UsageTracker
degrades gracefully: budget checking still runs, telemetry emission is skipped.

Spec reference: Document 2 (Plugin Spec), Section 6.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from datetime import datetime
from typing import Any

from ferrata.core.enums import AlertLevel
from ferrata.core.models import (
    BudgetStatus,
    CallContext,
    CallResult,
    PluginDecision,
)
from ferrata.plugins.defaults import NoBudgetProvider
from ferrata.plugins.interfaces import BudgetProvider

logger = logging.getLogger(__name__)

# Budget alert levels mapped to numeric gauge values for OTel
_ALERT_LEVEL_GAUGE = {
    AlertLevel.NONE: 0,
    AlertLevel.WARNING: 1,
    AlertLevel.CRITICAL: 2,
}


class BudgetBlocked(Exception):
    """
    Raised when UsageTracker blocks a call due to CRITICAL budget level.
    Caught by the gateway — caller receives a structured error response.
    """

    def __init__(self, tenant_id: str, message: str | None) -> None:
        self.tenant_id = tenant_id
        self.message = message
        super().__init__(
            f"Budget CRITICAL for tenant '{tenant_id}': {message or 'budget limit reached'}"
        )


class UsageTracker:
    """
    Plugin 6: UsageTracker

    Usage:
        tracker = UsageTracker(
            budget_provider=MyBudgetProvider(),
            budget_cache_ttl=60,
            otel_tracer=tracer,    # optional
            otel_meter=meter,      # optional
            emit_user_id=True,
        )
    """

    def __init__(
        self,
        budget_provider: BudgetProvider | None = None,
        budget_cache_ttl: int = 60,
        otel_tracer: Any = None,
        otel_meter: Any = None,
        emit_user_id: bool = True,
    ) -> None:
        """
        budget_provider:   Default NoBudgetProvider — no budget enforcement.
        budget_cache_ttl:  Seconds to cache BudgetStatus per tenant. Default 60s.
                           0 = no caching (every call hits BudgetProvider).
        otel_tracer:       OTel Tracer instance. None = no tracing.
        otel_meter:        OTel Meter instance. None = no metrics.
        emit_user_id:      False to omit user_id from all OTel attributes
                           (for privacy-sensitive deployments).
        """
        self._budget_provider = budget_provider or NoBudgetProvider()
        self._budget_cache_ttl = budget_cache_ttl
        self._tracer = otel_tracer
        self._meter = otel_meter
        self._emit_user_id = emit_user_id

        # In-process budget cache: tenant_id → (BudgetStatus, cached_at_epoch)
        self._budget_cache: dict[str, tuple[BudgetStatus, float]] = {}

        # OTel instruments — initialised lazily if meter is available
        self._instruments: dict[str, Any] = {}

    # ─── Public API ───────────────────────────────────────────────────────────

    async def before_call(self, ctx: CallContext) -> CallContext:
        """
        Check budget before tool executes.
        CRITICAL → block. WARNING → log and continue. NONE → continue.

        This is the one before_call responsibility for UsageTracker.
        Raises BudgetBlocked on CRITICAL.
        """
        started_at = time.monotonic()

        budget_status = await self._get_budget_cached(ctx.tenant_id)

        latency_ms = (time.monotonic() - started_at) * 1000

        if budget_status.alert_level == AlertLevel.CRITICAL:
            ctx.append_decision(PluginDecision(
                plugin_name="UsageTracker",
                action="BUDGET_BLOCKED",
                detail=(
                    f"Budget CRITICAL for tenant '{ctx.tenant_id}'. "
                    f"{budget_status.message or 'Budget limit reached.'}"
                ),
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            self._emit_gauge(
                "ferrata.budget.alert_level",
                _ALERT_LEVEL_GAUGE[AlertLevel.CRITICAL],
                ctx,
            )
            raise BudgetBlocked(ctx.tenant_id, budget_status.message)

        if budget_status.alert_level == AlertLevel.WARNING:
            logger.warning(
                "UsageTracker: budget WARNING for tenant '%s' (request %s): %s",
                ctx.tenant_id, ctx.request_id, budget_status.message,
            )
            self._emit_gauge(
                "ferrata.budget.alert_level",
                _ALERT_LEVEL_GAUGE[AlertLevel.WARNING],
                ctx,
            )

        return ctx

    async def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """
        Emit all OTel metrics and complete the root trace span.
        Always returns result unchanged — OTel failures are non-fatal.
        """
        started_at = time.monotonic()

        try:
            self._emit_metrics(ctx, result)
        except Exception as exc:
            # OTel failures are non-fatal — must never affect the observed system
            logger.warning(
                "UsageTracker: OTel metrics emission failed for request %s: %s",
                ctx.request_id, exc,
            )

        latency_ms = (time.monotonic() - started_at) * 1000
        ctx.append_decision(PluginDecision(
            plugin_name="UsageTracker",
            action="EMITTED",
            detail="Metrics emitted." if self._meter else "No OTel meter configured — metrics skipped.",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        return result

    # ─── Internal — budget cache ──────────────────────────────────────────────

    async def _get_budget_cached(self, tenant_id: str) -> BudgetStatus:
        """
        Return BudgetStatus, using in-process cache with TTL.
        Cache failures are non-fatal — fall through to BudgetProvider directly.
        BudgetProvider failures are non-fatal — return NONE as safe default.
        """
        if self._budget_cache_ttl > 0:
            cached = self._budget_cache.get(tenant_id)
            if cached is not None:
                status, cached_at = cached
                if (time.monotonic() - cached_at) < self._budget_cache_ttl:
                    return status

        try:
            status = await self._budget_provider.get_budget_status(tenant_id)
        except Exception as exc:
            logger.warning(
                "UsageTracker: BudgetProvider failed for tenant '%s': %s — "
                "treating as NONE (safe default)",
                tenant_id, exc,
            )
            status = BudgetStatus(alert_level=AlertLevel.NONE)

        if self._budget_cache_ttl > 0:
            self._budget_cache[tenant_id] = (status, time.monotonic())

        return status

    def invalidate_budget_cache(self, tenant_id: str) -> None:
        """Immediately invalidate the cached budget status for a tenant."""
        self._budget_cache.pop(tenant_id, None)

    # ─── Internal — OTel emission ─────────────────────────────────────────────

    def _base_attributes(self, ctx: CallContext) -> dict[str, str]:
        """Base OTel attributes present on every data point (spec Section 6.5)."""
        attrs = {
            "ferrata.tenant_id": ctx.tenant_id,
            "ferrata.function_name": ctx.tool_call.name,
        }
        if ctx.execution_context and ctx.execution_context.permission_result:
            pass  # outcome set below from final_result
        if self._emit_user_id and ctx.user_id:
            attrs["ferrata.user_id"] = ctx.user_id
        return attrs

    def _emit_metrics(self, ctx: CallContext, result: CallResult) -> None:
        """Emit all metrics from spec Section 6.5. Silently skipped if no meter."""
        if self._meter is None:
            return

        final = result.final_result
        outcome = final.status.value if final else "UNKNOWN"
        base = self._base_attributes(ctx)
        base["ferrata.outcome"] = outcome

        # ferrata.tool.calls.total
        self._get_counter("ferrata.tool.calls.total").add(1, base)

        # ferrata.tool.calls.duration (end-to-end)
        if final:
            self._get_histogram("ferrata.tool.calls.duration").record(
                final.latency_ms, base
            )

        # ferrata.tool.execution.duration (tool only)
        if final and final.latency_ms:
            self._get_histogram("ferrata.tool.execution.duration").record(
                final.latency_ms, base
            )

        # ferrata.tool.input.bytes
        if ctx.coerced_arguments is not None:
            try:
                size = len(json.dumps(ctx.coerced_arguments, default=str).encode())
                self._get_histogram("ferrata.tool.input.bytes").record(size, base)
            except Exception:
                pass

        # ferrata.tool.output.bytes
        if result.normalised_result:
            size = len(result.normalised_result.encode())
            self._get_histogram("ferrata.tool.output.bytes").record(size, base)

        # ferrata.tool.retries.total
        if result.retry_count and result.retry_count > 0:
            retry_attrs = {**base, "failure_type": outcome}
            self._get_counter("ferrata.tool.retries.total").add(
                result.retry_count, retry_attrs
            )

        # ferrata.tool.escalations.total
        if result.escalated:
            esc_attrs = {**base, "failure_type": outcome}
            self._get_counter("ferrata.tool.escalations.total").add(1, esc_attrs)

        # ferrata.router.tools.available / selected
        available = len(ctx.all_tenant_tools) if ctx.all_tenant_tools else 0
        selected = len(ctx.selected_tools) if ctx.selected_tools else 0
        self._get_histogram("ferrata.router.tools.available").record(available, base)
        self._get_histogram("ferrata.router.tools.selected").record(selected, base)
        if available > 0:
            ratio = selected / available
            self._get_histogram("ferrata.router.selection.ratio").record(ratio, base)

        # ferrata.output.truncated.total
        if result.was_truncated:
            self._get_counter("ferrata.output.truncated.total").add(1, base)

    def _emit_gauge(self, name: str, value: float, ctx: CallContext) -> None:
        """Emit a single gauge metric. Silently skipped if no meter."""
        if self._meter is None:
            return
        try:
            self._get_gauge(name).set(value, self._base_attributes(ctx))
        except Exception as exc:
            logger.warning("UsageTracker: gauge emission failed (%s): %s", name, exc)

    def _get_counter(self, name: str) -> Any:
        if name not in self._instruments:
            self._instruments[name] = self._meter.create_counter(name)
        return self._instruments[name]

    def _get_histogram(self, name: str) -> Any:
        if name not in self._instruments:
            self._instruments[name] = self._meter.create_histogram(name)
        return self._instruments[name]

    def _get_gauge(self, name: str) -> Any:
        if name not in self._instruments:
            self._instruments[name] = self._meter.create_gauge(name)
        return self._instruments[name]
