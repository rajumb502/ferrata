"""
ferrata/gateway.py

Ferrata — ToolGateway

The main entry point. Wires all 7 plugins into a two-method interface:

    tools = await gateway.get_tools(tenant_id, message, ...)
    result = await gateway.execute(tenant_id, tool_call, message, ...)

Pipeline order:

  Before tool execution (before_call chain):
    1. TenantIsolation   — authenticate, scope tool set
    2. SemanticRouter    — select relevant tools by semantic similarity
    3. SchemaValidator   — validate + coerce inbound arguments
    4. ExecutionSandbox  — permission, rate limit, timeout setup
    5. UsageTracker      — budget check (the one blocking before_call)
    6. AuditLogger       — WAL write (blocks if WAL fails)

  Tool execution

  After tool execution (after_call chain, reverse order):
    6. RetryManager      — classify, retry or escalate
    5. UsageTracker      — emit OTel metrics + traces
    4. AuditLogger       — update WAL, emit OTel log

Startup sequence:
    await gateway.startup()    — WAL replay, readiness check
    gateway.is_ready           — False during startup, True after

HTTP readiness:
    gateway.is_ready → /health/ready → 503 during startup, 200 when ready
"""

from __future__ import annotations

import logging
import uuid
import warnings
from datetime import datetime
from typing import Any, Callable, Coroutine

from ferrata.core.enums import FunctionResultStatus, IsolationError
from ferrata.core.models import (
    CallContext,
    CallResult,
    FunctionResult,
    RankedTool,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.plugins.audit_logger import AuditBlocked, AuditLogger
from ferrata.plugins.defaults import (
    AllowAllChecker,
    InMemoryEmbeddingCache,
    LogAndFailEscalation,
    ModelCorrectionOnlyPolicy,
    NoBudgetProvider,
    NoRedactionPolicy,
    NoWAL,
)
from ferrata.plugins.execution_sandbox import ExecutionSandbox, SandboxBlocked
from ferrata.plugins.retry_manager import RetryManager
from ferrata.plugins.schema_validator import SchemaValidator
from ferrata.plugins.semantic_router import SemanticRouter, RoutingFailed
from ferrata.plugins.tenant_isolation import TenantIsolation, IsolationRejected
from ferrata.plugins.usage_tracker import BudgetBlocked, UsageTracker

logger = logging.getLogger(__name__)


class GatewayNotReady(Exception):
    """Raised if execute() or get_tools() is called before startup() completes."""
    pass


class ToolGateway:
    """
    The Ferrata tool gateway.

    Minimal zero-infrastructure usage:

        gateway = ToolGateway(
            repository=InMemoryTenantToolRepository(),
            embedding_backend=LocalEmbedder(),
        )
        await gateway.startup()

        # Get tools for LLM
        tools = await gateway.get_tools(
            tenant_id="biz_unit_a",
            message="get the contract status",
        )

        # Execute a tool call from the LLM
        result = await gateway.execute(
            tenant_id="biz_unit_a",
            tool_call=ToolCall(name="get_contract", args={"id": "CT-001"}, id="call-1"),
            message="get the contract status",
            tool_fn=get_contract,
        )
    """

    def __init__(
        self,
        # ── Required ──────────────────────────────────────────────────────────
        repository,                             # TenantToolRepository
        embedding_backend=None,                 # EmbeddingBackend (required for routing)
        # ── Plugin overrides — all optional, sensible defaults ────────────────
        authenticator=None,                     # RequestAuthenticator
        permission_checker=None,                # PermissionChecker
        execution_policy=None,                  # ExecutionPolicy
        retry_policy=None,                      # RetryPolicy
        escalation_handler=None,                # EscalationHandler
        budget_provider=None,                   # BudgetProvider
        redaction_policy=None,                  # RedactionPolicy
        wal=None,                               # AuditWAL
        embedding_cache=None,                   # EmbeddingCache
        snapshot_backend=None,                  # SnapshotBackend (serverless)
        vector_store=None,                      # VectorStoreBackend (100+ tools)
        input_sanitizer=None,                   # InputSanitizer
        custom_validators=None,                 # [(name, TypeValidator), ...]
        # ── Gateway-level config ──────────────────────────────────────────────
        default_timeout: float | None = 30.0,
        max_tools: int = 15,
        min_similarity: float = 0.0,
        always_include_top: int = 3,
        top_p: float | None = None,
        max_output_size_kb: int | None = 50,
        max_input_size_kb: int | None = 64,
        coerce: bool = True,
        cache_ttl_seconds: int = 300,
        budget_cache_ttl: int = 60,
        otel_tracer=None,
        otel_meter=None,
        otel_logger=None,
        emit_user_id: bool = True,
    ) -> None:
        if repository is None:
            raise ValueError("ToolGateway requires a TenantToolRepository")

        self._is_ready = False

        # ── Assemble plugins ──────────────────────────────────────────────────

        self._tenant_isolation = TenantIsolation(
            repository=repository,
            authenticator=authenticator,
            cache_ttl_seconds=cache_ttl_seconds,
        )

        if embedding_backend is not None:
            self._semantic_router = SemanticRouter(
                embedding_backend=embedding_backend,
                cache=embedding_cache or InMemoryEmbeddingCache(),
                snapshot_backend=snapshot_backend,
                vector_store=vector_store,
                max_tools=max_tools,
                min_similarity=min_similarity,
                always_include_top=always_include_top,
                top_p=top_p,
            )
        else:
            self._semantic_router = None
            logger.warning(
                "ToolGateway: no embedding_backend configured — "
                "SemanticRouter disabled. All tenant tools will be returned as-is. "
                "Configure an EmbeddingBackend for semantic tool selection."
            )

        self._schema_validator = SchemaValidator(
            coerce=coerce,
            max_output_size_kb=max_output_size_kb,
            max_input_size_kb=max_input_size_kb,
            custom_validators=custom_validators or [],
            input_sanitizer=input_sanitizer,
        )

        self._execution_sandbox = ExecutionSandbox(
            permission_checker=permission_checker or AllowAllChecker(),
            execution_policy=execution_policy,
            default_timeout=default_timeout,
            max_input_size_kb=max_input_size_kb,
        )

        self._retry_manager = RetryManager(
            policy=retry_policy or ModelCorrectionOnlyPolicy(),
            escalation_handler=escalation_handler or LogAndFailEscalation(),
        )

        self._usage_tracker = UsageTracker(
            budget_provider=budget_provider or NoBudgetProvider(),
            budget_cache_ttl=budget_cache_ttl,
            otel_tracer=otel_tracer,
            otel_meter=otel_meter,
            emit_user_id=emit_user_id,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._audit_logger = AuditLogger(
                wal=wal or NoWAL(),
                redaction_policy=redaction_policy or NoRedactionPolicy(suppress_warning=True),
                otel_logger=otel_logger,
            )

    # ─── Lifecycle ────────────────────────────────────────────────────────────

    async def startup(self) -> None:
        """
        Run startup sequence:
          1. WAL crash recovery replay
          2. Set is_ready = True

        Must be awaited before calling get_tools() or execute().
        HTTP servers should expose /health/ready returning 503 until is_ready=True.
        """
        logger.info("ToolGateway: starting up...")

        shipped = await self._audit_logger.replay_unshipped()
        if shipped > 0:
            logger.info("ToolGateway: replayed %d unshipped audit records from WAL", shipped)

        self._is_ready = True
        logger.info("ToolGateway: ready.")

    async def shutdown(self) -> None:
        """Graceful shutdown — flush any pending telemetry."""
        self._is_ready = False
        logger.info("ToolGateway: shut down.")

    @property
    def is_ready(self) -> bool:
        """
        True after startup() completes. False during startup or after shutdown.
        Use for /health/ready endpoint.
        """
        return self._is_ready

    # ─── Public API ───────────────────────────────────────────────────────────

    async def get_tools(
        self,
        tenant_id: str,
        message: str,
        user_id: str | None = None,
        request_id: str | None = None,
        headers: dict[str, str] | None = None,
        options: RequestOptions | None = None,
    ) -> list[ToolDefinition]:
        """
        Return the semantically-ranked tools this tenant can use for this message.

        Called before the LLM to populate the tools parameter.
        The LLM then selects one or more tools and the host calls execute().

        Returns a list of ToolDefinition (not RankedTool — caller gets clean shapes).
        Returns empty list if tenant has no tools or SemanticRouter selected none.
        """
        self._check_ready()

        # Minimal tool call placeholder — get_tools doesn't execute anything
        placeholder_call = ToolCall(
            name="__get_tools__",
            args={},
            id=request_id or str(uuid.uuid4()),
        )

        try:
            ctx = await self._tenant_isolation.before_call(
                tenant_id=tenant_id,
                user_id=user_id,
                request_id=request_id,
                message=message,
                tool_call=placeholder_call,
                options=options or RequestOptions(),
                headers=headers or {},
            )
        except IsolationRejected as e:
            logger.warning(
                "ToolGateway.get_tools: isolation rejected for tenant '%s': %s",
                tenant_id, e.detail,
            )
            return []

        if not ctx.all_tenant_tools:
            return []

        if self._semantic_router is not None:
            try:
                ctx = await self._semantic_router.before_call(ctx)
            except RoutingFailed as e:
                logger.error(
                    "ToolGateway.get_tools: routing failed for request %s: %s",
                    ctx.request_id, e.detail,
                )
                # Fall back to returning all tenant tools unranked
                return [t for t in ctx.all_tenant_tools if t.is_active]

            return [rt.tool for rt in ctx.selected_tools]

        # No semantic router — return all tenant tools
        return [t for t in ctx.all_tenant_tools if t.is_active]

    async def execute(
        self,
        tenant_id: str,
        tool_call: ToolCall,
        message: str,
        tool_fn: Callable[..., Coroutine[Any, Any, Any]],
        user_id: str | None = None,
        request_id: str | None = None,
        headers: dict[str, str] | None = None,
        options: RequestOptions | None = None,
        attempt_number: int = 1,
    ) -> CallResult:
        """
        Execute a tool call through the full pipeline.

        tool_fn:        The async Python function to call. Receives coerced_arguments
                        as keyword arguments.
        attempt_number: Pass > 1 when retrying after VALIDATION_ERROR self-correction.
                        The gateway tracks attempt count for RetryManager.

        Returns a CallResult. Check result.succeeded for the outcome.
        Check result.pending_retry to know if the LLM should self-correct.
        """
        self._check_ready()

        result = CallResult(request_id=request_id or str(uuid.uuid4()))

        # ── Before-call pipeline ──────────────────────────────────────────────

        # 1. TenantIsolation
        try:
            ctx = await self._tenant_isolation.before_call(
                tenant_id=tenant_id,
                user_id=user_id,
                request_id=request_id,
                message=message,
                tool_call=tool_call,
                options=options or RequestOptions(),
                headers=headers or {},
            )
        except IsolationRejected as e:
            return self._blocked_result(
                result, e.error.value, e.detail, request_id
            )

        # 2. SemanticRouter
        if self._semantic_router is not None:
            try:
                ctx = await self._semantic_router.before_call(ctx)
            except RoutingFailed as e:
                return self._blocked_result(result, e.error.value, e.detail, ctx.request_id)
        else:
            # No router — treat all tenant tools as selected
            ctx.selected_tools = [
                RankedTool(tool=t, similarity_score=1.0, rank=i + 1)
                for i, t in enumerate(ctx.all_tenant_tools)
            ]

        # 3. SchemaValidator
        ctx = await self._schema_validator.before_call(ctx)
        if ctx.validation_errors:
            # Validation failure — return structured error to LLM for self-correction
            fn_result = FunctionResult(
                status=FunctionResultStatus.VALIDATION_ERROR,
                latency_ms=0.0,
                error_message=str(ctx.validation_result),
            )
            result = await self._retry_manager.after_call(
                ctx, result, fn_result, attempt_number
            )
            await self._usage_tracker.after_call(ctx, result)
            await self._audit_logger.after_call(ctx, result)
            return result

        # 4. ExecutionSandbox
        try:
            ctx = await self._execution_sandbox.before_call(ctx)
        except SandboxBlocked as e:
            return self._blocked_result(result, e.error.value, e.detail, ctx.request_id)

        # 5. UsageTracker budget check
        try:
            ctx = await self._usage_tracker.before_call(ctx)
        except BudgetBlocked as e:
            return self._blocked_result(
                result, "BUDGET_CRITICAL",
                f"Budget CRITICAL for tenant '{tenant_id}'.", ctx.request_id
            )

        # 6. AuditLogger WAL write
        try:
            ctx = await self._audit_logger.before_call(ctx)
        except AuditBlocked as e:
            return self._blocked_result(result, "AUDIT_BLOCKED", e.reason, ctx.request_id)

        # ── Tool execution ────────────────────────────────────────────────────

        fn_result = await self._execution_sandbox.execute_tool(ctx, tool_fn)

        # ── After-call pipeline (plugins run in reverse order) ────────────────

        # Set raw result on CallResult for SchemaValidator after_call
        result.raw_result = fn_result.raw_result

        # SchemaValidator after_call — normalise output
        result = self._schema_validator.after_call(ctx, result)

        # RetryManager
        result = await self._retry_manager.after_call(
            ctx, result, fn_result, attempt_number
        )

        # UsageTracker
        result = await self._usage_tracker.after_call(ctx, result)

        # AuditLogger
        result = await self._audit_logger.after_call(ctx, result)

        return result

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _check_ready(self) -> None:
        if not self._is_ready:
            raise GatewayNotReady(
                "ToolGateway is not ready. "
                "Await gateway.startup() before calling get_tools() or execute()."
            )

    def _blocked_result(
        self,
        result: CallResult,
        error_code: str,
        detail: str,
        request_id: str | None,
    ) -> CallResult:
        """Build a CallResult for a pipeline block (no tool execution)."""
        result.final_result = FunctionResult(
            status=FunctionResultStatus.POLICY_BLOCKED,
            latency_ms=0.0,
            error_message=f"[{error_code}] {detail}",
        )
        result.retry_count = 0
        result.escalated = False
        result.pending_retry = False
        return result
