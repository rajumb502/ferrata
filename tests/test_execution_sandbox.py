"""
ferrata/tests/test_execution_sandbox.py

Ferrata — ExecutionSandbox Tests

Run from the project root:
    python3 tests/test_execution_sandbox.py
"""

import asyncio
import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import FunctionResultStatus, SandboxError
from ferrata.core.models import (
    CallContext,
    CallResult,
    PermissionResult,
    PolicyContext,
    PolicyResult,
    RankedTool,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.plugins.defaults import AllowAllChecker, NoOpPolicy
from ferrata.plugins.interfaces import ExecutionPolicy, PermissionChecker
from ferrata.plugins.execution_sandbox import ExecutionSandbox, SandboxBlocked


# ─── Test runner ─────────────────────────────────────────────────────────────

passed = 0
failed = 0

def test(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        print(f"  PASS  {name}")
        passed += 1
    else:
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))
        failed += 1

def section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_tool(
    name: str = "get_contract",
    schema: dict | None = None,
    timeout_override: float | None = None,
    max_input_size_kb: int | None = None,
) -> ToolDefinition:
    import dataclasses
    tool = ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name=name,
        version=1,
        checksum=ToolDefinition.compute_checksum(name, f"Tool: {name}", ()),
        description=f"Tool: {name}",
        tags=(),
        input_schema=schema or {},
        output_schema=None,
        owner="test",
        tenant_ids=("tenant_a",),
    )
    if timeout_override is not None:
        tool = dataclasses.replace(tool, timeout_override=timeout_override)
    if max_input_size_kb is not None:
        tool = dataclasses.replace(tool, max_input_size_kb=max_input_size_kb)
    return tool

def make_context(
    tool_name: str = "get_contract",
    coerced_args: dict | None = None,
    tool: ToolDefinition | None = None,
    options: RequestOptions | None = None,
) -> CallContext:
    the_tool = tool or make_tool(tool_name)
    ctx = CallContext(
        tenant_id="tenant_a",
        user_id="alice",
        request_id=str(uuid.uuid4()),
        message="call the tool",
        tool_call=ToolCall(name=tool_name, args=coerced_args or {}, id="call-1"),
        options=options or RequestOptions(),
        routing_context=None,
    )
    ctx.all_tenant_tools = [the_tool]
    ctx.selected_tools = [RankedTool(tool=the_tool, similarity_score=0.9, rank=1)]
    ctx.coerced_arguments = coerced_args or {}
    return ctx


# ─── Tests ───────────────────────────────────────────────────────────────────

async def run_tests():

    section("Happy path — all four sub-components pass")

    sandbox = ExecutionSandbox()
    ctx = make_context(coerced_args={"contract_id": "CT-001"})
    await sandbox.before_call(ctx)

    test("before_call succeeds", ctx.execution_context is not None)
    test("4 decisions appended (sanitization, permission, policy, timeout)",
         len(ctx.plugin_decisions) == 4)
    test("sanitization decision is ALLOWED",
         ctx.plugin_decisions[0].action == "ALLOWED")
    test("permission decision is ALLOWED",
         ctx.plugin_decisions[1].action == "ALLOWED")
    test("policy decision is ALLOWED",
         ctx.plugin_decisions[2].action == "ALLOWED")
    test("timeout decision is ALLOWED",
         ctx.plugin_decisions[3].action == "ALLOWED")
    test("execution_context.sanitization_allowed is True",
         ctx.execution_context.sanitization_allowed == True)
    test("execution_context.effective_timeout is 30.0 (gateway default)",
         ctx.execution_context.effective_timeout == 30.0)


    section("Sub-component 1: Sanitization — input size limit")

    sb_size = ExecutionSandbox(max_input_size_kb=1)
    ctx_big = make_context(coerced_args={"data": "x" * 2000})
    try:
        await sb_size.before_call(ctx_big)
        test("oversized payload should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("oversized payload raises SandboxBlocked", True)
        test("error code is INPUT_TOO_LARGE", e.error == SandboxError.INPUT_TOO_LARGE)
        test("sanitization decision is BLOCKED",
             ctx_big.plugin_decisions[0].action == "BLOCKED")
        test("pipeline stops after sanitization (only 1 decision)",
             len(ctx_big.plugin_decisions) == 1)


    section("Sub-component 1: Sanitization — null required field")

    schema = {"properties": {"contract_id": {"type": "string"}}, "required": ["contract_id"]}
    tool_req = make_tool(schema=schema)

    # Null required field
    ctx_null = make_context(coerced_args={"contract_id": None}, tool=tool_req)
    sb_null = ExecutionSandbox()
    try:
        await sb_null.before_call(ctx_null)
        test("null required field should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("null required field raises SandboxBlocked", True)
        test("error code is NULL_REQUIRED_FIELD",
             e.error == SandboxError.NULL_REQUIRED_FIELD)

    # Empty string required field
    ctx_empty = make_context(coerced_args={"contract_id": "   "}, tool=tool_req)
    try:
        await sb_null.before_call(ctx_empty)
        test("whitespace-only required field should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("whitespace-only required field raises SandboxBlocked", True)
        test("error code is NULL_REQUIRED_FIELD for whitespace",
             e.error == SandboxError.NULL_REQUIRED_FIELD)

    # Valid required field — passes
    ctx_valid = make_context(coerced_args={"contract_id": "CT-001"}, tool=tool_req)
    await sb_null.before_call(ctx_valid)
    test("valid required field passes sanitization",
         ctx_valid.plugin_decisions[0].action == "ALLOWED")


    section("Sub-component 2: Permission — denial")

    class DenyAll(PermissionChecker):
        async def check(self, tenant_id, user_id, function_name, arguments) -> PermissionResult:
            return PermissionResult(allowed=False, reason="User not authorised for this tool")

    class DenyWithReason(PermissionChecker):
        async def check(self, tenant_id, user_id, function_name, arguments) -> PermissionResult:
            return PermissionResult(allowed=False, reason="RBAC: missing role 'legal'")

    sb_deny = ExecutionSandbox(permission_checker=DenyAll())
    ctx_denied = make_context()
    try:
        await sb_deny.before_call(ctx_denied)
        test("denied permission should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("denied permission raises SandboxBlocked", True)
        test("error code is PERMISSION_DENIED",
             e.error == SandboxError.PERMISSION_DENIED)
        test("caller receives generic message (not internal reason)",
             "Permission denied" in e.detail and "not authorised" not in e.detail)
        test("pipeline stops after permission (sanitization + permission = 2 decisions)",
             len(ctx_denied.plugin_decisions) == 2)

    # Denial reason must NOT appear in the SandboxBlocked detail (security)
    sb_rbac = ExecutionSandbox(permission_checker=DenyWithReason())
    ctx_rbac = make_context()
    try:
        await sb_rbac.before_call(ctx_rbac)
    except SandboxBlocked as e:
        test("internal RBAC reason not exposed in SandboxBlocked detail",
             "legal" not in e.detail and "RBAC" not in e.detail)


    section("Sub-component 2: Permission — infrastructure failure")

    class BrokenPermissionChecker(PermissionChecker):
        async def check(self, tenant_id, user_id, function_name, arguments) -> PermissionResult:
            raise ConnectionError("Permission service down")

    sb_broken_perm = ExecutionSandbox(permission_checker=BrokenPermissionChecker())
    ctx_broken_perm = make_context()
    try:
        await sb_broken_perm.before_call(ctx_broken_perm)
        test("broken permission service should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("broken permission service raises SandboxBlocked", True)
        test("error code is PERMISSION_SERVICE_UNAVAILABLE",
             e.error == SandboxError.PERMISSION_SERVICE_UNAVAILABLE)


    section("Sub-component 2: Permission — does NOT consume policy quota")

    policy_eval_count = 0

    class CountingPolicy(ExecutionPolicy):
        async def evaluate(self, tenant_id, user_id, function_name, context) -> PolicyResult:
            nonlocal policy_eval_count
            policy_eval_count += 1
            return PolicyResult(allowed=True)

    sb_quota = ExecutionSandbox(
        permission_checker=DenyAll(),
        execution_policy=CountingPolicy(),
    )
    policy_eval_count = 0
    ctx_quota = make_context()
    try:
        await sb_quota.before_call(ctx_quota)
    except SandboxBlocked:
        pass

    test("policy NOT evaluated when permission is denied (quota not consumed)",
         policy_eval_count == 0)


    section("Sub-component 3: ExecutionPolicy — rate limit block")

    class BlockingPolicy(ExecutionPolicy):
        async def evaluate(self, tenant_id, user_id, function_name, context) -> PolicyResult:
            return PolicyResult(
                allowed=False,
                reason="Rate limit exceeded: 100 calls/min",
                retry_after=42,
            )

    sb_policy = ExecutionSandbox(execution_policy=BlockingPolicy())
    ctx_policy = make_context()
    try:
        await sb_policy.before_call(ctx_policy)
        test("blocked policy should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("blocked policy raises SandboxBlocked", True)
        test("error code is RATE_LIMITED", e.error == SandboxError.RATE_LIMITED)
        test("retry_after is preserved", e.retry_after == 42)
        test("detail contains rate limit message",
             "Rate limit" in e.detail)


    section("Sub-component 3: ExecutionPolicy — infrastructure failure")

    class BrokenPolicy(ExecutionPolicy):
        async def evaluate(self, tenant_id, user_id, function_name, context) -> PolicyResult:
            raise ConnectionError("Counter service down")

    sb_broken_policy = ExecutionSandbox(execution_policy=BrokenPolicy())
    ctx_broken_policy = make_context()
    try:
        await sb_broken_policy.before_call(ctx_broken_policy)
        test("broken policy service should raise SandboxBlocked", False)
    except SandboxBlocked as e:
        test("broken policy service raises SandboxBlocked", True)
        test("error code is POLICY_SERVICE_UNAVAILABLE",
             e.error == SandboxError.POLICY_SERVICE_UNAVAILABLE)


    section("Sub-component 3: ExecutionPolicy — skip_policy option")

    policy_calls = 0

    class TrackingPolicy(ExecutionPolicy):
        async def evaluate(self, tenant_id, user_id, function_name, context) -> PolicyResult:
            nonlocal policy_calls
            policy_calls += 1
            return PolicyResult(allowed=True)

    sb_skip = ExecutionSandbox(execution_policy=TrackingPolicy())

    # Without skip — policy runs
    policy_calls = 0
    ctx_noskip = make_context(options=RequestOptions())
    await sb_skip.before_call(ctx_noskip)
    test("policy evaluated when skip_policy not set", policy_calls == 1)

    # With skip_policy=True — policy does not run
    policy_calls = 0
    ctx_skip = make_context(options=RequestOptions(skip_policy=True))
    await sb_skip.before_call(ctx_skip)
    test("policy NOT evaluated when skip_policy=True", policy_calls == 0)
    test("POLICY_SKIPPED decision appended",
         any(d.action == "POLICY_SKIPPED" for d in ctx_skip.plugin_decisions))


    section("Sub-component 4: Timeout — resolution priority")

    # Gateway default (30s) — no overrides
    sb_timeout = ExecutionSandbox(default_timeout=30.0)
    ctx_t1 = make_context()
    await sb_timeout.before_call(ctx_t1)
    test("no override: effective_timeout = gateway default (30.0s)",
         ctx_t1.execution_context.effective_timeout == 30.0)
    test("timeout detail mentions gateway default",
         "gateway default" in ctx_t1.plugin_decisions[3].detail)

    # Per-tool override (60s)
    tool_timeout = make_tool(timeout_override=60.0)
    ctx_t2 = make_context(tool=tool_timeout)
    await sb_timeout.before_call(ctx_t2)
    test("per-tool timeout_override (60s) takes priority over gateway default",
         ctx_t2.execution_context.effective_timeout == 60.0)
    test("timeout detail mentions per-tool",
         "per-tool" in ctx_t2.plugin_decisions[3].detail)

    # Per-request override (5s) — highest priority
    opts_timeout = RequestOptions(timeout=5.0)
    ctx_t3 = make_context(tool=tool_timeout, options=opts_timeout)
    await sb_timeout.before_call(ctx_t3)
    test("per-request timeout (5s) takes priority over per-tool (60s)",
         ctx_t3.execution_context.effective_timeout == 5.0)
    test("timeout detail mentions per-request",
         "per-request" in ctx_t3.plugin_decisions[3].detail)

    # No timeout at any level
    sb_no_timeout = ExecutionSandbox(default_timeout=None)
    ctx_t4 = make_context()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        await sb_no_timeout.before_call(ctx_t4)
    test("all timeouts None: effective_timeout is None",
         ctx_t4.execution_context.effective_timeout is None)


    section("execute_tool — success")

    async def fast_tool(contract_id: str) -> dict:
        return {"contract_id": contract_id, "status": "active"}

    sb_exec = ExecutionSandbox()
    ctx_exec = make_context(coerced_args={"contract_id": "CT-001"})
    await sb_exec.before_call(ctx_exec)
    result = await sb_exec.execute_tool(ctx_exec, fast_tool)

    test("successful tool: status is SUCCESS",
         result.status == FunctionResultStatus.SUCCESS)
    test("successful tool: raw_output is dict",
         isinstance(result.raw_result, dict))
    test("successful tool: raw_output has contract_id",
         result.raw_result.get("contract_id") == "CT-001")
    test("successful tool: latency_ms is positive", result.latency_ms > 0)


    section("execute_tool — Ferrata timeout")

    async def slow_tool(**kwargs) -> dict:
        await asyncio.sleep(10.0)
        return {"done": True}

    sb_fast_timeout = ExecutionSandbox(default_timeout=0.05)
    ctx_timeout = make_context()
    await sb_fast_timeout.before_call(ctx_timeout)
    result_timeout = await sb_fast_timeout.execute_tool(ctx_timeout, slow_tool)

    test("timed-out tool: status is TIMEOUT_FERRATA",
         result_timeout.status == FunctionResultStatus.TIMEOUT_FERRATA)
    test("timed-out tool: error_message mentions timeout",
         "timed out" in result_timeout.error_message.lower())


    section("execute_tool — tool raises exception → TOOL_ERROR")

    async def broken_tool(**kwargs) -> dict:
        raise ValueError("Database connection failed")

    sb_err = ExecutionSandbox()
    ctx_err = make_context()
    await sb_err.before_call(ctx_err)
    result_err = await sb_err.execute_tool(ctx_err, broken_tool)

    test("tool exception: status is TOOL_ERROR",
         result_err.status == FunctionResultStatus.TOOL_ERROR)
    test("tool exception: error_message contains exception text",
         "Database connection failed" in result_err.error_message)


    section("after_call — passthrough")

    sb_after = ExecutionSandbox()
    ctx_after = make_context()
    await sb_after.before_call(ctx_after)
    result_after = CallResult(request_id="req-1")
    returned = sb_after.after_call(ctx_after, result_after)
    test("after_call returns result unchanged", returned is result_after)


    section("Decision ordering — 4 decisions in correct sub-component order")

    sb_order = ExecutionSandbox()
    ctx_order = make_context(coerced_args={"contract_id": "CT-001"})
    await sb_order.before_call(ctx_order)

    names = [d.plugin_name for d in ctx_order.plugin_decisions]
    test("decision 1 is Sanitization",  names[0] == "ExecutionSandbox.Sanitization")
    test("decision 2 is Permission",    names[1] == "ExecutionSandbox.Permission")
    test("decision 3 is Policy",        names[2] == "ExecutionSandbox.Policy")
    test("decision 4 is Timeout",       names[3] == "ExecutionSandbox.Timeout")


    print(f"\n{'═' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'═' * 60}\n")

    if failed > 0:
        sys.exit(1)


asyncio.run(run_tests())
