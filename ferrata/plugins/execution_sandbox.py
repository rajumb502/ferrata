"""
ferrata/plugins/execution_sandbox.py

Ferrata — Plugin 4: ExecutionSandbox

The last checkpoint before a tool executes. Four sub-components in strict order:

  1. Sanitization    — defence-in-depth size limit + null/empty required field check
  2. Permission      — can this tenant/user call this tool with these arguments?
  3. ExecutionPolicy — is this call allowed right now? (rate limits, time windows)
  4. Timeout Setup   — wrap tool execution with effective timeout

A denial at any step stops immediately — subsequent steps do not run.
Permission denial does NOT consume ExecutionPolicy quota.

This is a governance checkpoint, not OS-level process isolation.

Spec reference: Document 2 (Plugin Spec), Section 4.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import warnings
from datetime import datetime
from typing import Any, Callable, Coroutine

from ferrata.core.enums import FunctionResultStatus, SandboxError
from ferrata.core.models import (
    CallContext,
    CallResult,
    ExecutionContext,
    FunctionResult,
    PermissionResult,
    PluginDecision,
    PolicyContext,
    PolicyResult,
    ToolDefinition,
)
from ferrata.plugins.defaults import AllowAllChecker, NoOpPolicy
from ferrata.plugins.interfaces import ExecutionPolicy, PermissionChecker

logger = logging.getLogger(__name__)


class SandboxBlocked(Exception):
    """
    Raised internally when ExecutionSandbox decides to block a call.
    Caught by the gateway — caller receives a structured error response.
    Never propagates beyond the gateway.
    """

    def __init__(
        self,
        error: SandboxError,
        detail: str,
        retry_after: int | None = None,
    ) -> None:
        self.error = error
        self.detail = detail
        self.retry_after = retry_after
        super().__init__(f"[{error.value}] {detail}")


class ExecutionSandbox:
    """
    Plugin 4: ExecutionSandbox

    Usage:
        sandbox = ExecutionSandbox(
            permission_checker=MyRBACChecker(),
            execution_policy=RateLimitPolicy(...),
            default_timeout=30.0,
            max_input_size_kb=64,
        )
    """

    def __init__(
        self,
        permission_checker: PermissionChecker | None = None,
        execution_policy: ExecutionPolicy | None = None,
        default_timeout: float | None = 30.0,
        max_input_size_kb: int | None = 64,
    ) -> None:
        """
        permission_checker:  Default AllowAllChecker — allows all calls.
        execution_policy:    Default None — no rate limiting or time windows.
        default_timeout:     Default 30s. None = no global timeout (startup WARNING).
        max_input_size_kb:   Defence-in-depth only — SchemaValidator is primary.
                             None = no global limit.
        """
        if default_timeout is None:
            warnings.warn(
                "ExecutionSandbox: default_timeout is None — tools will run to natural "
                "completion with no timeout unless per-request or per-tool timeout is set. "
                "Set a default_timeout before deploying to production.",
                UserWarning,
                stacklevel=2,
            )

        self._permission_checker = permission_checker or AllowAllChecker()
        self._execution_policy = execution_policy or NoOpPolicy()
        self._default_timeout = default_timeout
        self._max_input_size_kb = max_input_size_kb

    # ─── Public API ───────────────────────────────────────────────────────────

    async def before_call(self, ctx: CallContext) -> CallContext:
        """
        Run all four sub-components. Raises SandboxBlocked if any sub-component
        denies the call. On success, populates ctx.execution_context.
        """
        tool = _find_tool(ctx.tool_call.name, ctx.selected_tools)

        # ── Sub-component 1: Sanitization ─────────────────────────────────────
        await self._run_sanitization(ctx, tool)

        # ── Sub-component 2: Permission ───────────────────────────────────────
        permission_result = await self._run_permission(ctx)

        # ── Sub-component 3: ExecutionPolicy ──────────────────────────────────
        policy_result = await self._run_policy(ctx)

        # ── Sub-component 4: Timeout setup ────────────────────────────────────
        effective_timeout = self._resolve_timeout(ctx, tool)
        self._record_timeout_decision(ctx, effective_timeout)

        # Determine timeout_source for ExecutionContext
        opts_timeout = getattr(ctx.options, "timeout", None)
        tool_timeout_val = getattr(tool, "timeout_override", None) if tool else None
        if opts_timeout is not None:
            timeout_source = "request"
        elif tool_timeout_val is not None:
            timeout_source = "tool"
        elif effective_timeout is not None:
            timeout_source = "gateway"
        else:
            timeout_source = "none"

        # Populate ExecutionContext — read by RetryManager and AuditLogger
        ctx.execution_context = ExecutionContext(
            effective_timeout=effective_timeout,
            permission_result=permission_result,
            policy_result=policy_result,
            sanitization_allowed=True,
            timeout_source=timeout_source,
        )

        return ctx

    async def execute_tool(
        self,
        ctx: CallContext,
        tool_fn: Callable[..., Coroutine[Any, Any, Any]],
    ) -> FunctionResult:
        """
        Execute the tool function with the effective timeout from ExecutionContext.

        Returns a FunctionResult — either SUCCESS or a timeout/error status.
        Never raises an exception — all failures are returned as FunctionResult.

        Called by the gateway after before_call() succeeds.
        """
        timeout = ctx.execution_context.effective_timeout if ctx.execution_context else self._default_timeout
        started_at = time.monotonic()

        try:
            if timeout is not None:
                raw = await asyncio.wait_for(
                    tool_fn(**ctx.coerced_arguments),
                    timeout=timeout,
                )
            else:
                raw = await tool_fn(**ctx.coerced_arguments)

            latency_ms = (time.monotonic() - started_at) * 1000
            return FunctionResult(
                status=FunctionResultStatus.SUCCESS,
                latency_ms=latency_ms,
                raw_result=raw,
            )

        except asyncio.TimeoutError:
            latency_ms = (time.monotonic() - started_at) * 1000
            logger.warning(
                "ExecutionSandbox: Ferrata timeout (%.1fs) for tool '%s' (request %s)",
                timeout, ctx.tool_call.name, ctx.request_id,
            )
            return FunctionResult(
                status=FunctionResultStatus.TIMEOUT_FERRATA,
                latency_ms=latency_ms,
                error_message=f"Tool '{ctx.tool_call.name}' timed out after {timeout}s.",
            )

        except Exception as exc:
            latency_ms = (time.monotonic() - started_at) * 1000
            logger.error(
                "ExecutionSandbox: tool '%s' raised %s: %s (request %s)",
                ctx.tool_call.name, type(exc).__name__, exc, ctx.request_id,
            )
            return FunctionResult(
                status=FunctionResultStatus.TOOL_ERROR,
                latency_ms=latency_ms,
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """Passthrough — all ExecutionSandbox work happens in before_call."""
        return result

    # ─── Sub-components ───────────────────────────────────────────────────────

    async def _run_sanitization(
        self,
        ctx: CallContext,
        tool: ToolDefinition | None,
    ) -> None:
        """
        Sub-component 1: Defence-in-depth size limit and null/empty field check.

        Note: SchemaValidator is the primary enforcement point for both of these.
        This is a second line of defence — catches cases where SchemaValidator
        was bypassed or misconfigured.

        Raises SandboxBlocked on failure.
        """
        started_at = time.monotonic()
        args = ctx.coerced_arguments or {}

        # Check 1: Serialised payload size
        tool_max_kb = getattr(tool, "max_input_size_kb", None) if tool else None
        effective_max_kb = tool_max_kb if tool_max_kb is not None else self._max_input_size_kb

        if effective_max_kb is not None:
            try:
                serialised_size = len(json.dumps(args, ensure_ascii=False).encode("utf-8"))
            except Exception:
                serialised_size = len(str(args).encode("utf-8"))

            if serialised_size > effective_max_kb * 1024:
                latency_ms = (time.monotonic() - started_at) * 1000
                detail = (
                    f"Input payload {serialised_size / 1024:.1f}KB exceeds "
                    f"limit {effective_max_kb}KB for tool '{ctx.tool_call.name}'."
                )
                ctx.append_decision(PluginDecision(
                    plugin_name="ExecutionSandbox.Sanitization",
                    action="BLOCKED",
                    detail=detail,
                    timestamp=datetime.utcnow(),
                    latency_ms=latency_ms,
                ))
                raise SandboxBlocked(SandboxError.INPUT_TOO_LARGE, detail)

        # Check 2: Null/empty required fields
        if tool and tool.input_schema:
            required_fields = set(tool.input_schema.get("required", []))
            for field_name in required_fields:
                value = args.get(field_name)
                if value is None or (isinstance(value, str) and not value.strip()):
                    latency_ms = (time.monotonic() - started_at) * 1000
                    detail = (
                        f"Required field '{field_name}' is null or empty "
                        f"in tool '{ctx.tool_call.name}'."
                    )
                    ctx.append_decision(PluginDecision(
                        plugin_name="ExecutionSandbox.Sanitization",
                        action="BLOCKED",
                        detail=detail,
                        timestamp=datetime.utcnow(),
                        latency_ms=latency_ms,
                    ))
                    raise SandboxBlocked(SandboxError.NULL_REQUIRED_FIELD, detail)

        latency_ms = (time.monotonic() - started_at) * 1000
        ctx.append_decision(PluginDecision(
            plugin_name="ExecutionSandbox.Sanitization",
            action="ALLOWED",
            detail="Payload size and required fields OK.",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

    async def _run_permission(self, ctx: CallContext) -> PermissionResult:
        """
        Sub-component 2: Permission check.

        Denial reasons are logged internally — NEVER returned to caller.
        Permission denial does NOT consume ExecutionPolicy quota.

        Raises SandboxBlocked on denial or infrastructure failure.
        """
        started_at = time.monotonic()

        try:
            result = await self._permission_checker.check(
                ctx.tenant_id,
                ctx.user_id,
                ctx.tool_call.name,
                ctx.coerced_arguments or {},
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - started_at) * 1000
            logger.error(
                "ExecutionSandbox: permission service unavailable for '%s' (request %s): %s",
                ctx.tool_call.name, ctx.request_id, exc,
            )
            ctx.append_decision(PluginDecision(
                plugin_name="ExecutionSandbox.Permission",
                action="BLOCKED",
                detail="Permission service unavailable.",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            raise SandboxBlocked(
                SandboxError.PERMISSION_SERVICE_UNAVAILABLE,
                f"Permission service unavailable: {type(exc).__name__}",
            ) from exc

        latency_ms = (time.monotonic() - started_at) * 1000

        if not result.allowed:
            # Log reason internally — never expose to caller
            logger.warning(
                "ExecutionSandbox: permission denied for tenant '%s' user '%s' "
                "tool '%s' (request %s): %s",
                ctx.tenant_id, ctx.user_id, ctx.tool_call.name,
                ctx.request_id, result.reason,
            )
            ctx.append_decision(PluginDecision(
                plugin_name="ExecutionSandbox.Permission",
                action="DENIED",
                detail="[permission denial reason logged internally only]",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            raise SandboxBlocked(
                SandboxError.PERMISSION_DENIED,
                "Permission denied.",  # generic — never reveal internal reason
            )

        ctx.append_decision(PluginDecision(
            plugin_name="ExecutionSandbox.Permission",
            action="ALLOWED",
            detail=f"Permission granted for '{ctx.tool_call.name}'.",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))
        return result

    async def _run_policy(self, ctx: CallContext) -> PolicyResult | None:
        """
        Sub-component 3: ExecutionPolicy check (rate limits, time windows).

        skip_policy=True bypasses this entirely — for internal/admin calls.

        Raises SandboxBlocked if policy denies the call.
        Returns None if no policy is configured or policy is skipped.
        """
        started_at = time.monotonic()

        # skip_policy option
        skip = getattr(ctx.options, "skip_policy", False) or False
        if skip:
            latency_ms = (time.monotonic() - started_at) * 1000
            ctx.append_decision(PluginDecision(
                plugin_name="ExecutionSandbox.Policy",
                action="POLICY_SKIPPED",
                detail="skip_policy=True on request options.",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            return None

        policy_context = PolicyContext(
            timestamp=datetime.utcnow(),
            call_count=None,
        )

        try:
            result = await self._execution_policy.evaluate(
                ctx.tenant_id,
                ctx.user_id,
                ctx.tool_call.name,
                policy_context,
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - started_at) * 1000
            logger.error(
                "ExecutionSandbox: policy service unavailable for '%s' (request %s): %s",
                ctx.tool_call.name, ctx.request_id, exc,
            )
            ctx.append_decision(PluginDecision(
                plugin_name="ExecutionSandbox.Policy",
                action="BLOCKED",
                detail="Policy service unavailable.",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            raise SandboxBlocked(
                SandboxError.POLICY_SERVICE_UNAVAILABLE,
                f"Policy service unavailable: {type(exc).__name__}",
            ) from exc

        latency_ms = (time.monotonic() - started_at) * 1000

        if not result.allowed:
            detail = result.reason or "Call blocked by ExecutionPolicy."
            if result.retry_after:
                detail += f" Retry after {result.retry_after}s."

            ctx.append_decision(PluginDecision(
                plugin_name="ExecutionSandbox.Policy",
                action="BLOCKED",
                detail=detail,
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            raise SandboxBlocked(
                SandboxError.RATE_LIMITED,
                detail,
                retry_after=result.retry_after,
            )

        ctx.append_decision(PluginDecision(
            plugin_name="ExecutionSandbox.Policy",
            action="ALLOWED",
            detail="Policy check passed.",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))
        return result

    def _resolve_timeout(
        self,
        ctx: CallContext,
        tool: ToolDefinition | None,
    ) -> float | None:
        """
        Resolve effective timeout using Convention C-1:
          options.timeout ?? tool.timeout_override ?? default_timeout ?? None

        None at all levels = no asyncio.wait_for wrapper — tool runs to completion.
        """
        # Per-request override
        opts_timeout = getattr(ctx.options, "timeout", None)
        if opts_timeout is not None:
            return float(opts_timeout)

        # Per-tool override
        if tool is not None:
            tool_timeout = getattr(tool, "timeout_override", None)
            if tool_timeout is not None:
                return float(tool_timeout)

        # Gateway default
        return self._default_timeout

    def _record_timeout_decision(
        self,
        ctx: CallContext,
        effective_timeout: float | None,
    ) -> None:
        """Append the timeout sub-component decision record."""
        opts_timeout = getattr(ctx.options, "timeout", None)
        tool = _find_tool(ctx.tool_call.name, ctx.selected_tools)
        tool_timeout = getattr(tool, "timeout_override", None) if tool else None

        if effective_timeout is None:
            detail = "No timeout configured — tool runs to natural completion."
            source = "none"
        elif opts_timeout is not None:
            detail = f"Effective timeout: {effective_timeout}s (per-request override)."
            source = "per-request"
        elif tool_timeout is not None:
            detail = f"Effective timeout: {effective_timeout}s (per-tool override)."
            source = "per-tool"
        else:
            detail = f"Effective timeout: {effective_timeout}s (gateway default)."
            source = "gateway-default"

        ctx.append_decision(PluginDecision(
            plugin_name="ExecutionSandbox.Timeout",
            action="ALLOWED",
            detail=detail,
            timestamp=datetime.utcnow(),
            latency_ms=0.0,
        ))


# ─── Pure helpers ─────────────────────────────────────────────────────────────

def _find_tool(tool_name: str, selected_tools: list) -> ToolDefinition | None:
    for ranked in (selected_tools or []):
        if ranked.tool.name == tool_name:
            return ranked.tool
    return None
