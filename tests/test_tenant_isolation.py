"""
Ferrata — TenantIsolation Tests

Run from the project root:
    python3 tests/test_tenant_isolation.py
"""

import asyncio
import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import IsolationError
from ferrata.core.models import RequestOptions, ToolCall, ToolDefinition
from ferrata.plugins.defaults import InMemoryTenantToolRepository, NoAuthenticator
from ferrata.plugins.interfaces import RequestAuthenticator, TenantToolRepository
from ferrata.plugins.tenant_isolation import TenantIsolation, IsolationRejected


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

def make_tool(name: str = "get_contract", tenant_ids: tuple = ("biz_unit_a",)) -> ToolDefinition:
    return ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name=name,
        version=1,
        checksum=ToolDefinition.compute_checksum(name, f"Tool: {name}", ()),
        description=f"Tool: {name}",
        tags=(),
        input_schema={},
        output_schema=None,
        owner="test",
        tenant_ids=tenant_ids,
    )

def make_tool_call(name: str = "get_contract") -> ToolCall:
    return ToolCall(name=name, args={}, id=str(uuid.uuid4()))

def make_repo(*tools: ToolDefinition) -> InMemoryTenantToolRepository:
    repo = InMemoryTenantToolRepository()
    for tool in tools:
        repo.register_tool(tool, tenant_ids=list(tool.tenant_ids))
    return repo

async def call_before(
    plugin: TenantIsolation,
    tenant_id: str | None = "biz_unit_a",
    user_id: str | None = None,
    request_id: str | None = None,
    message: str = "get the contract",
    tool_name: str = "get_contract",
    options: RequestOptions | None = None,
    headers: dict | None = None,
):
    return await plugin.before_call(
        tenant_id=tenant_id,
        user_id=user_id,
        request_id=request_id,
        message=message,
        tool_call=make_tool_call(tool_name),
        options=options,
        headers=headers,
    )


# ─── Tests ───────────────────────────────────────────────────────────────────

async def run_tests():

    # ── Basic happy path ──────────────────────────────────────────────────────
    section("Happy path — valid tenant, tools available")

    tool = make_tool("get_contract", tenant_ids=("biz_unit_a",))
    repo = make_repo(tool)
    plugin = TenantIsolation(repository=repo)

    ctx = await call_before(plugin, tenant_id="biz_unit_a")

    test("before_call returns a CallContext", ctx is not None)
    test("tenant_id set correctly", ctx.tenant_id == "biz_unit_a")
    test("all_tenant_tools populated", len(ctx.all_tenant_tools) == 1)
    test("tool name correct", ctx.all_tenant_tools[0].name == "get_contract")
    test("plugin_decisions has one entry", len(ctx.plugin_decisions) == 1)
    test("decision action is SCOPED", ctx.plugin_decisions[0].action == "SCOPED")
    test("decision plugin_name is TenantIsolation",
         ctx.plugin_decisions[0].plugin_name == "TenantIsolation")
    test("decision latency_ms is non-negative",
         ctx.plugin_decisions[0].latency_ms >= 0.0)
    test("decision detail mentions tool count",
         "1 tool(s)" in ctx.plugin_decisions[0].detail)


    # ── request_id handling ───────────────────────────────────────────────────
    section("request_id — auto-generated if absent")

    ctx_no_rid = await call_before(plugin, request_id=None)
    test("request_id auto-generated when absent", bool(ctx_no_rid.request_id))
    test("auto-generated request_id looks like a UUID",
         len(ctx_no_rid.request_id) == 36 and ctx_no_rid.request_id.count("-") == 4)

    ctx_with_rid = await call_before(plugin, request_id="my-custom-id-123")
    test("caller-supplied request_id preserved", ctx_with_rid.request_id == "my-custom-id-123")


    # ── user_id handling ──────────────────────────────────────────────────────
    section("user_id — optional, passed through")

    ctx_no_uid = await call_before(plugin, user_id=None)
    test("user_id=None is valid", ctx_no_uid.user_id is None)

    ctx_with_uid = await call_before(plugin, user_id="alice")
    test("user_id passed through correctly", ctx_with_uid.user_id == "alice")


    # ── routing_context ───────────────────────────────────────────────────────
    section("routing_context — from RequestOptions")

    opts_with_ctx = RequestOptions(routing_context="retrieve contract for audit")
    ctx_with_routing = await call_before(plugin, options=opts_with_ctx)
    test("routing_context set from options",
         ctx_with_routing.routing_context == "retrieve contract for audit")

    ctx_no_routing = await call_before(plugin, options=None)
    test("routing_context is None when not in options",
         ctx_no_routing.routing_context is None)


    # ── Missing tenant_id ─────────────────────────────────────────────────────
    section("Missing tenant_id — rejected before pipeline starts")

    try:
        await call_before(plugin, tenant_id=None)
        test("missing tenant_id should raise IsolationRejected", False,
             "no exception was raised")
    except IsolationRejected as e:
        test("missing tenant_id raises IsolationRejected", True)
        test("error code is MISSING_TENANT_ID",
             e.error == IsolationError.MISSING_TENANT_ID)


    # ── default_tenant_id ────────────────────────────────────────────────────
    section("default_tenant_id — single-tenant deployment convenience")

    plugin_with_default = TenantIsolation(
        repository=repo,
        default_tenant_id="biz_unit_a",
    )
    ctx_default = await call_before(plugin_with_default, tenant_id=None)
    test("default_tenant_id used when tenant_id absent",
         ctx_default.tenant_id == "biz_unit_a")
    test("tools scoped correctly via default_tenant_id",
         len(ctx_default.all_tenant_tools) == 1)

    # Explicit tenant_id takes priority over default
    tool_b = make_tool("get_market_data", tenant_ids=("biz_unit_b",))
    repo_b = InMemoryTenantToolRepository()
    repo_b.register_tool(tool, tenant_ids=["biz_unit_a"])
    repo_b.register_tool(tool_b, tenant_ids=["biz_unit_b"])

    plugin_default_a = TenantIsolation(repository=repo_b, default_tenant_id="biz_unit_a")
    ctx_explicit_b = await call_before(plugin_default_a, tenant_id="biz_unit_b")
    test("explicit tenant_id overrides default_tenant_id",
         ctx_explicit_b.tenant_id == "biz_unit_b")
    test("correct tools for explicitly-specified tenant",
         ctx_explicit_b.all_tenant_tools[0].name == "get_market_data")


    # ── Empty tool set ────────────────────────────────────────────────────────
    section("Empty tool set — not an error (security property)")

    empty_repo = InMemoryTenantToolRepository()  # no tools registered
    plugin_empty = TenantIsolation(repository=empty_repo)

    ctx_empty = await call_before(plugin_empty, tenant_id="unknown_tenant")
    test("unknown tenant returns empty tool set (not an error)",
         ctx_empty.all_tenant_tools == [])
    test("decision is still SCOPED with 0 tools",
         ctx_empty.plugin_decisions[0].action == "SCOPED")
    test("decision detail mentions 0 tools",
         "0 tool(s)" in ctx_empty.plugin_decisions[0].detail)


    # ── Multiple tools for tenant ─────────────────────────────────────────────
    section("Multiple tools — all returned, none from other tenants")

    tool_c1 = make_tool("get_contract", tenant_ids=("corp",))
    tool_c2 = make_tool("get_invoice", tenant_ids=("corp",))
    tool_c3 = make_tool("get_employee", tenant_ids=("hr_only",))

    multi_repo = InMemoryTenantToolRepository()
    multi_repo.register_tool(tool_c1, tenant_ids=["corp"])
    multi_repo.register_tool(tool_c2, tenant_ids=["corp"])
    multi_repo.register_tool(tool_c3, tenant_ids=["hr_only"])

    plugin_multi = TenantIsolation(repository=multi_repo)

    ctx_corp = await call_before(plugin_multi, tenant_id="corp")
    test("corp tenant gets exactly 2 tools", len(ctx_corp.all_tenant_tools) == 2)
    corp_names = {t.name for t in ctx_corp.all_tenant_tools}
    test("corp gets correct tools (not hr_only tools)",
         corp_names == {"get_contract", "get_invoice"})

    ctx_hr = await call_before(plugin_multi, tenant_id="hr_only")
    test("hr_only tenant gets exactly 1 tool", len(ctx_hr.all_tenant_tools) == 1)
    test("hr_only gets correct tool", ctx_hr.all_tenant_tools[0].name == "get_employee")


    # ── Inactive tools filtered out ───────────────────────────────────────────
    section("Inactive tools — excluded from tenant tool set")

    import dataclasses
    active_tool = make_tool("active_tool", tenant_ids=("tenant_x",))
    inactive_tool = dataclasses.replace(
        make_tool("inactive_tool", tenant_ids=("tenant_x",)),
        is_active=False,
    )

    inactive_repo = InMemoryTenantToolRepository()
    inactive_repo.register_tool(active_tool, tenant_ids=["tenant_x"])
    inactive_repo.register_tool(inactive_tool, tenant_ids=["tenant_x"])

    plugin_inactive = TenantIsolation(repository=inactive_repo)
    ctx_inactive = await call_before(plugin_inactive, tenant_id="tenant_x")
    test("inactive tools excluded from tool set", len(ctx_inactive.all_tenant_tools) == 1)
    test("only active tool returned", ctx_inactive.all_tenant_tools[0].name == "active_tool")


    # ── Authentication ────────────────────────────────────────────────────────
    section("Authentication — RequestAuthenticator integration")

    class AlwaysRejectAuth(RequestAuthenticator):
        async def authenticate(self, tenant_id: str, headers: dict) -> bool:
            return False

    class HeaderKeyAuth(RequestAuthenticator):
        """Accepts requests with X-API-Key: secret123"""
        async def authenticate(self, tenant_id: str, headers: dict) -> bool:
            return headers.get("X-API-Key") == "secret123"

    class BrokenAuth(RequestAuthenticator):
        """Simulates auth service being down"""
        async def authenticate(self, tenant_id: str, headers: dict) -> bool:
            raise ConnectionError("Auth service unreachable")

    reject_plugin = TenantIsolation(repository=repo, authenticator=AlwaysRejectAuth())
    try:
        await call_before(reject_plugin, tenant_id="biz_unit_a")
        test("AlwaysRejectAuth should raise IsolationRejected", False)
    except IsolationRejected as e:
        test("AlwaysRejectAuth raises IsolationRejected", True)
        test("error code is AUTHENTICATION_FAILED",
             e.error == IsolationError.AUTHENTICATION_FAILED)

    # HeaderKeyAuth — wrong key
    key_plugin = TenantIsolation(repository=repo, authenticator=HeaderKeyAuth())
    try:
        await call_before(key_plugin, tenant_id="biz_unit_a",
                         headers={"X-API-Key": "wrong_key"})
        test("wrong API key should raise IsolationRejected", False)
    except IsolationRejected as e:
        test("wrong API key raises IsolationRejected", True)
        test("error is AUTHENTICATION_FAILED for wrong key",
             e.error == IsolationError.AUTHENTICATION_FAILED)

    # HeaderKeyAuth — correct key
    ctx_auth = await call_before(key_plugin, tenant_id="biz_unit_a",
                                  headers={"X-API-Key": "secret123"})
    test("correct API key proceeds to pipeline", ctx_auth is not None)
    test("correct API key: tools still scoped", len(ctx_auth.all_tenant_tools) == 1)

    # Broken auth service → AUTH_SERVICE_UNAVAILABLE
    broken_plugin = TenantIsolation(repository=repo, authenticator=BrokenAuth())
    try:
        await call_before(broken_plugin, tenant_id="biz_unit_a")
        test("broken auth should raise IsolationRejected", False)
    except IsolationRejected as e:
        test("broken auth raises IsolationRejected", True)
        test("error code is AUTH_SERVICE_UNAVAILABLE",
             e.error == IsolationError.AUTH_SERVICE_UNAVAILABLE)


    # ── Repository failure ────────────────────────────────────────────────────
    section("Repository failure — REPOSITORY_UNAVAILABLE")

    class BrokenRepo(TenantToolRepository):
        async def get_tools_for_tenant(self, tenant_id: str):
            raise ConnectionError("DB connection lost")

    broken_repo_plugin = TenantIsolation(repository=BrokenRepo())
    try:
        await call_before(broken_repo_plugin, tenant_id="biz_unit_a")
        test("broken repo should raise IsolationRejected", False)
    except IsolationRejected as e:
        test("broken repo raises IsolationRejected", True)
        test("error code is REPOSITORY_UNAVAILABLE",
             e.error == IsolationError.REPOSITORY_UNAVAILABLE)


    # ── Caching ───────────────────────────────────────────────────────────────
    section("Caching — tool list cache with TTL")

    call_count = 0

    class CountingRepo(TenantToolRepository):
        async def get_tools_for_tenant(self, tenant_id: str):
            nonlocal call_count
            call_count += 1
            return [make_tool("cached_tool", tenant_ids=(tenant_id,))]

    counting_repo = CountingRepo()
    cache_plugin = TenantIsolation(repository=counting_repo, cache_ttl_seconds=300)

    call_count = 0
    await call_before(cache_plugin, tenant_id="cache_tenant")
    await call_before(cache_plugin, tenant_id="cache_tenant")
    await call_before(cache_plugin, tenant_id="cache_tenant")
    test("repository called only once for 3 calls with same tenant (cache hit)",
         call_count == 1)

    # Different tenant — separate cache entry
    await call_before(cache_plugin, tenant_id="other_tenant")
    test("repository called for new tenant (cache miss)",
         call_count == 2)

    # Cache invalidation
    cache_plugin.invalidate_cache("cache_tenant")
    await call_before(cache_plugin, tenant_id="cache_tenant")
    test("repository called again after cache invalidation",
         call_count == 3)

    # TTL=0 disables caching
    call_count = 0
    no_cache_plugin = TenantIsolation(repository=counting_repo, cache_ttl_seconds=0)
    await call_before(no_cache_plugin, tenant_id="no_cache_tenant")
    await call_before(no_cache_plugin, tenant_id="no_cache_tenant")
    test("TTL=0 calls repository on every request (no caching)",
         call_count == 2)


    # ── after_call passthrough ────────────────────────────────────────────────
    section("after_call — passthrough, returns result unchanged")

    from ferrata.core.models import CallResult
    ctx_for_after = await call_before(plugin, tenant_id="biz_unit_a")
    result = CallResult(request_id="req-after")
    returned = plugin.after_call(ctx_for_after, result)
    test("after_call returns result unchanged", returned is result)


    # ── Wildcard tenant access ────────────────────────────────────────────────
    section("Wildcard access — tenant can see all tools")

    wildcard_repo = InMemoryTenantToolRepository()
    t1 = make_tool("tool_one", tenant_ids=("some_tenant",))
    t2 = make_tool("tool_two", tenant_ids=("some_tenant",))
    wildcard_repo.register_tool(t1, tenant_ids=["some_tenant"])
    wildcard_repo.register_tool(t2, tenant_ids=["some_tenant"])
    wildcard_repo.grant_all_tools("super_admin")

    wildcard_plugin = TenantIsolation(repository=wildcard_repo)
    ctx_wildcard = await call_before(wildcard_plugin, tenant_id="super_admin")
    test("wildcard tenant gets all tools", len(ctx_wildcard.all_tenant_tools) == 2)


    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'═' * 60}\n")

    if failed > 0:
        sys.exit(1)


asyncio.run(run_tests())
