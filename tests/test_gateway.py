"""
ferrata/tests/test_gateway.py

Ferrata — ToolGateway Integration Tests

These are end-to-end tests that exercise the full pipeline.
Run from the project root:
    python3 tests/test_gateway.py
"""

import asyncio
import sys
import os
import uuid
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import AlertLevel, FunctionResultStatus
from ferrata.core.models import (
    BudgetStatus,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.gateway import ToolGateway, GatewayNotReady
from ferrata.plugins.defaults import InMemoryTenantToolRepository
from ferrata.plugins.interfaces import (
    BudgetProvider,
    EmbeddingBackend,
    PermissionChecker,
)
from ferrata.core.models import PermissionResult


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


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def make_tool(name: str, tenant_ids: list[str] | None = None) -> ToolDefinition:
    tids = tuple(tenant_ids or ["tenant_a"])
    return ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name=name,
        version=1,
        checksum=ToolDefinition.compute_checksum(name, f"Tool: {name}", ()),
        description=f"Tool: {name}",
        tags=(),
        input_schema={
            "properties": {"contract_id": {"type": "string"}},
            "required": ["contract_id"],
        },
        output_schema=None,
        owner="test",
        tenant_ids=tids,
    )

def make_repo(*tools: ToolDefinition) -> InMemoryTenantToolRepository:
    repo = InMemoryTenantToolRepository()
    for t in tools:
        repo.register_tool(t, tenant_ids=list(t.tenant_ids))
    return repo

def make_tool_call(name: str = "get_contract", args: dict | None = None) -> ToolCall:
    return ToolCall(
        name=name,
        args=args or {"contract_id": "CT-001"},
        id=str(uuid.uuid4()),
    )

class FakeEmbedder(EmbeddingBackend):
    """Returns identical vectors for everything — all tools score equally."""
    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]
    @property
    def model_id(self) -> str:
        return "fake-v1"

def make_gateway(
    tools: list[ToolDefinition] | None = None,
    tenant_id: str = "tenant_a",
    **kwargs,
) -> ToolGateway:
    tool_list = tools or [make_tool("get_contract")]
    repo = make_repo(*tool_list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gw = ToolGateway(
            repository=repo,
            embedding_backend=FakeEmbedder(),
            **kwargs,
        )
    # Pre-load embeddings for the router
    for tool in tool_list:
        gw._semantic_router.store_embedding(tool.tool_id, [1.0, 0.0, 0.0])
    return gw


# ─── Tool functions ────────────────────────────────────────────────────────────

async def get_contract(contract_id: str) -> dict:
    return {"contract_id": contract_id, "status": "active", "value": 50000}

async def fail_tool(contract_id: str) -> dict:
    raise ValueError("Downstream database unavailable")

async def slow_tool(contract_id: str) -> dict:
    await asyncio.sleep(10.0)
    return {"done": True}


# ─── Tests ────────────────────────────────────────────────────────────────────

async def run_tests():

    section("Gateway lifecycle — startup() required before execute()")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gw_not_ready = ToolGateway(
            repository=make_repo(make_tool("get_contract")),
        )
    try:
        await gw_not_ready.execute(
            tenant_id="tenant_a",
            tool_call=make_tool_call(),
            message="test",
            tool_fn=get_contract,
        )
        test("execute() before startup() should raise GatewayNotReady", False)
    except GatewayNotReady:
        test("execute() before startup() raises GatewayNotReady", True)

    try:
        await gw_not_ready.get_tools("tenant_a", "test")
        test("get_tools() before startup() should raise GatewayNotReady", False)
    except GatewayNotReady:
        test("get_tools() before startup() raises GatewayNotReady", True)

    test("is_ready is False before startup()", not gw_not_ready.is_ready)
    await gw_not_ready.startup()
    test("is_ready is True after startup()", gw_not_ready.is_ready)
    await gw_not_ready.shutdown()
    test("is_ready is False after shutdown()", not gw_not_ready.is_ready)


    section("get_tools() — returns semantically selected tools")

    tool_a = make_tool("get_contract")
    tool_b = make_tool("get_market_data")
    gw = make_gateway(tools=[tool_a, tool_b])
    await gw.startup()

    tools = await gw.get_tools("tenant_a", "get the contract status")
    test("get_tools: returns list of ToolDefinition", isinstance(tools, list))
    test("get_tools: returns 2 tools for tenant with 2 tools", len(tools) == 2)
    test("get_tools: returns ToolDefinition objects",
         all(isinstance(t, ToolDefinition) for t in tools))

    # Unknown tenant — returns empty list (security: no enumeration)
    tools_unknown = await gw.get_tools("unknown_tenant", "anything")
    test("get_tools: unknown tenant returns empty list", tools_unknown == [])

    # Invalid auth
    from ferrata.plugins.interfaces import RequestAuthenticator

    class RejectAuth(RequestAuthenticator):
        async def authenticate(self, tenant_id, headers) -> bool:
            return False

    gw_auth = make_gateway(authenticator=RejectAuth())
    await gw_auth.startup()
    tools_auth = await gw_auth.get_tools("tenant_a", "anything")
    test("get_tools: auth failure returns empty list (not exception)", tools_auth == [])


    section("execute() — full pipeline happy path")

    gw2 = make_gateway()
    await gw2.startup()

    result = await gw2.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call("get_contract", {"contract_id": "CT-001"}),
        message="get the contract",
        tool_fn=get_contract,
    )

    test("execute: result is not None", result is not None)
    test("execute: succeeded is True", result.succeeded)
    test("execute: final_result.status is SUCCESS",
         result.final_result.status == FunctionResultStatus.SUCCESS)
    test("execute: retry_count is 0", result.retry_count == 0)
    test("execute: escalated is False", result.escalated == False)
    test("execute: normalised_result is populated",
         bool(result.normalised_result))
    test("execute: normalised_result contains contract data",
         "active" in result.normalised_result)


    section("execute() — tool raises exception → TOOL_ERROR")

    gw3 = make_gateway()
    await gw3.startup()

    result_err = await gw3.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=fail_tool,
    )
    test("tool exception: final_result.status is TOOL_ERROR",
         result_err.final_result.status == FunctionResultStatus.TOOL_ERROR)
    test("tool exception: succeeded is False", not result_err.succeeded)
    test("tool exception: escalated is True (TOOL_ERROR is hard-escalate)",
         result_err.escalated == True)


    section("execute() — Ferrata timeout → TIMEOUT_FERRATA")

    gw_timeout = make_gateway(default_timeout=0.05)
    await gw_timeout.startup()

    result_timeout = await gw_timeout.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=slow_tool,
    )
    test("timeout: final_result.status is TIMEOUT_FERRATA",
         result_timeout.final_result.status == FunctionResultStatus.TIMEOUT_FERRATA)
    test("timeout: succeeded is False", not result_timeout.succeeded)


    section("execute() — validation failure returns structured error")

    # Schema requires contract_id but we pass wrong type
    schema_tool = ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name="get_contract",
        version=1,
        checksum=ToolDefinition.compute_checksum("get_contract", "x", ()),
        description="x",
        tags=(),
        input_schema={
            "properties": {
                "start_date": {"type": "string", "format": "date"},
            },
            "required": ["start_date"],
        },
        output_schema=None,
        owner="test",
        tenant_ids=("tenant_a",),
    )
    repo_schema = make_repo(schema_tool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gw_schema = ToolGateway(
            repository=repo_schema,
            embedding_backend=FakeEmbedder(),
        )
    gw_schema._semantic_router.store_embedding(schema_tool.tool_id, [1.0, 0.0, 0.0])
    await gw_schema.startup()

    result_val = await gw_schema.execute(
        tenant_id="tenant_a",
        tool_call=ToolCall(
            name="get_contract",
            args={"start_date": "not-a-date"},
            id="call-1",
        ),
        message="test",
        tool_fn=get_contract,
    )
    test("validation failure: final_result status is VALIDATION_ERROR",
         result_val.final_result.status == FunctionResultStatus.VALIDATION_ERROR)
    test("validation failure: succeeded is False", not result_val.succeeded)


    section("execute() — unknown tenant → blocked")

    gw4 = make_gateway()
    await gw4.startup()

    result_unknown = await gw4.execute(
        tenant_id="no_such_tenant",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=get_contract,
    )
    # Unknown tenant gets empty tool set → schema validator can't find the tool
    # → pipeline returns a block result
    test("unknown tenant: succeeded is False", not result_unknown.succeeded)


    section("execute() — permission denied")

    class DenyAll(PermissionChecker):
        async def check(self, tenant_id, user_id, function_name, arguments
                        ) -> PermissionResult:
            return PermissionResult(allowed=False, reason="Access denied")

    gw_deny = make_gateway(permission_checker=DenyAll())
    await gw_deny.startup()

    result_deny = await gw_deny.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=get_contract,
    )
    test("permission denied: succeeded is False", not result_deny.succeeded)


    section("execute() — budget CRITICAL blocks before tool executes")

    tool_called = False

    async def spy_tool(contract_id: str) -> dict:
        nonlocal tool_called
        tool_called = True
        return {"status": "ok"}

    class CriticalBudget(BudgetProvider):
        async def get_budget_status(self, tenant_id) -> BudgetStatus:
            return BudgetStatus(alert_level=AlertLevel.CRITICAL, message="Limit hit")

    gw_budget = make_gateway(budget_provider=CriticalBudget())
    await gw_budget.startup()

    tool_called = False
    result_budget = await gw_budget.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=spy_tool,
    )
    test("CRITICAL budget: succeeded is False", not result_budget.succeeded)
    test("CRITICAL budget: tool function was NOT called", not tool_called)


    section("execute() — per-request timeout override")

    gw_rt = make_gateway(default_timeout=30.0)  # 30s gateway default
    await gw_rt.startup()

    # Override to 0.05s per-request
    opts = RequestOptions(timeout=0.05)
    result_rt = await gw_rt.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=slow_tool,
        options=opts,
    )
    test("per-request timeout override: TIMEOUT_FERRATA",
         result_rt.final_result.status == FunctionResultStatus.TIMEOUT_FERRATA)


    section("execute() — output truncation")

    async def big_result_tool(contract_id: str) -> dict:
        return {"data": "x" * 100_000}  # ~100KB

    gw_trunc = make_gateway(max_output_size_kb=1)
    await gw_trunc.startup()

    result_trunc = await gw_trunc.execute(
        tenant_id="tenant_a",
        tool_call=make_tool_call(),
        message="test",
        tool_fn=big_result_tool,
    )
    test("large output: succeeded is True", result_trunc.succeeded)
    test("large output: was_truncated is True", result_trunc.was_truncated)
    test("large output: truncation notice in result",
         "[Result truncated" in result_trunc.normalised_result)


    section("execute() — no embedding_backend: all tools returned")

    repo_norouter = make_repo(make_tool("get_contract"), make_tool("get_invoice"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gw_norouter = ToolGateway(repository=repo_norouter)
    await gw_norouter.startup()

    tools_norouter = await gw_norouter.get_tools("tenant_a", "anything")
    test("no router: get_tools returns all tenant tools", len(tools_norouter) == 2)


    print(f"\n{'═' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'═' * 60}\n")

    if failed > 0:
        sys.exit(1)


asyncio.run(run_tests())
