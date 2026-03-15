"""
ferrata/tests/test_usage_audit.py

Ferrata — UsageTracker and AuditLogger Tests

Run from the project root:
    python3 tests/test_usage_audit.py
"""

import asyncio
import sys
import os
import uuid
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import AlertLevel, FunctionResultStatus
from ferrata.core.models import (
    AuditRecord,
    BudgetStatus,
    CallContext,
    CallResult,
    FunctionResult,
    RankedTool,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.plugins.defaults import NoBudgetProvider, NoRedactionPolicy, NoWAL
from ferrata.plugins.interfaces import AuditWAL, BudgetProvider, RedactionPolicy
from ferrata.plugins.usage_tracker import UsageTracker, BudgetBlocked
from ferrata.plugins.audit_logger import AuditLogger, AuditBlocked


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

def make_tool(name: str = "get_contract") -> ToolDefinition:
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
        tenant_ids=("tenant_a",),
    )

def make_context(tool_name: str = "get_contract") -> CallContext:
    tool = make_tool(tool_name)
    ctx = CallContext(
        tenant_id="tenant_a",
        user_id="alice",
        request_id=str(uuid.uuid4()),
        message="call the tool",
        tool_call=ToolCall(name=tool_name, args={"contract_id": "CT-001"}, id="call-1"),
        options=RequestOptions(),
        routing_context="get contract details",
    )
    ctx.all_tenant_tools = [tool]
    ctx.selected_tools = [RankedTool(tool=tool, similarity_score=0.9, rank=1)]
    ctx.coerced_arguments = {"contract_id": "CT-001"}
    ctx.raw_arguments = {"contract_id": "CT-001"}
    ctx.validation_errors = []
    return ctx

def make_result(
    status: FunctionResultStatus = FunctionResultStatus.SUCCESS,
) -> CallResult:
    result = CallResult(request_id=str(uuid.uuid4()))
    result.final_result = FunctionResult(
        status=status,
        latency_ms=15.0,
        error_message=None if status == FunctionResultStatus.SUCCESS else f"Error: {status.value}",
    )
    result.retry_count = 0
    result.escalated = False
    result.was_truncated = False
    result.normalised_result = '{"status": "active"}' if status == FunctionResultStatus.SUCCESS else None
    return result


# ─── UsageTracker Tests ───────────────────────────────────────────────────────

async def run_usage_tests():

    section("UsageTracker — happy path (no budget issues)")

    tracker = UsageTracker()
    ctx = make_context()
    result = make_result()

    await tracker.before_call(ctx)
    await tracker.after_call(ctx, result)

    test("before_call: no decision on NONE budget (no budget decision appended)",
         not any(d.plugin_name == "UsageTracker" and d.action == "BUDGET_BLOCKED"
                 for d in ctx.plugin_decisions))
    test("after_call: EMITTED decision appended",
         any(d.plugin_name == "UsageTracker" and d.action == "EMITTED"
             for d in ctx.plugin_decisions))
    test("after_call: result returned unchanged", True)  # no exception = success


    section("UsageTracker — budget WARNING: logs but does not block")

    class WarnBudget(BudgetProvider):
        async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
            return BudgetStatus(
                alert_level=AlertLevel.WARNING,
                message="80% of monthly budget consumed",
            )

    tracker_warn = UsageTracker(budget_provider=WarnBudget())
    ctx_warn = make_context()
    await tracker_warn.before_call(ctx_warn)  # should NOT raise
    test("WARNING budget: before_call does not raise BudgetBlocked", True)
    test("WARNING budget: no BUDGET_BLOCKED decision",
         not any(d.action == "BUDGET_BLOCKED" for d in ctx_warn.plugin_decisions))


    section("UsageTracker — budget CRITICAL: blocks before tool executes")

    class CriticalBudget(BudgetProvider):
        async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
            return BudgetStatus(
                alert_level=AlertLevel.CRITICAL,
                message="Monthly budget exhausted",
            )

    tracker_crit = UsageTracker(budget_provider=CriticalBudget())
    ctx_crit = make_context()
    try:
        await tracker_crit.before_call(ctx_crit)
        test("CRITICAL budget should raise BudgetBlocked", False)
    except BudgetBlocked as e:
        test("CRITICAL budget raises BudgetBlocked", True)
        test("BudgetBlocked has correct tenant_id", e.tenant_id == "tenant_a")
        test("BudgetBlocked has message", "exhausted" in e.message.lower())
        test("BUDGET_BLOCKED decision appended",
             any(d.action == "BUDGET_BLOCKED" for d in ctx_crit.plugin_decisions))


    section("UsageTracker — budget provider failure: safe default (NONE)")

    class BrokenBudget(BudgetProvider):
        async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
            raise ConnectionError("Budget service unreachable")

    tracker_broken = UsageTracker(budget_provider=BrokenBudget())
    ctx_broken = make_context()
    await tracker_broken.before_call(ctx_broken)  # should NOT raise
    test("BudgetProvider failure: treated as NONE (no block)", True)


    section("UsageTracker — budget cache")

    call_count = 0

    class CountingBudget(BudgetProvider):
        async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
            nonlocal call_count
            call_count += 1
            return BudgetStatus(alert_level=AlertLevel.NONE)

    tracker_cache = UsageTracker(
        budget_provider=CountingBudget(),
        budget_cache_ttl=300,
    )
    call_count = 0
    ctx1 = make_context()
    ctx2 = make_context()
    ctx3 = make_context()
    await tracker_cache.before_call(ctx1)
    await tracker_cache.before_call(ctx2)
    await tracker_cache.before_call(ctx3)
    test("budget cached: BudgetProvider called only once for 3 requests",
         call_count == 1)

    # Cache invalidation
    tracker_cache.invalidate_budget_cache("tenant_a")
    await tracker_cache.before_call(make_context())
    test("after invalidation: BudgetProvider called again",
         call_count == 2)

    # TTL=0 disables caching
    call_count = 0
    tracker_no_cache = UsageTracker(
        budget_provider=CountingBudget(),
        budget_cache_ttl=0,
    )
    await tracker_no_cache.before_call(make_context())
    await tracker_no_cache.before_call(make_context())
    test("TTL=0: BudgetProvider called every request", call_count == 2)


    section("UsageTracker — OTel emission failure is non-fatal")

    class FakeMeter:
        """Meter that throws on every metric call."""
        def create_counter(self, name):
            return BrokenInstrument()
        def create_histogram(self, name):
            return BrokenInstrument()
        def create_gauge(self, name):
            return BrokenInstrument()

    class BrokenInstrument:
        def add(self, *a, **kw): raise RuntimeError("OTel collector down")
        def record(self, *a, **kw): raise RuntimeError("OTel collector down")
        def set(self, *a, **kw): raise RuntimeError("OTel collector down")

    tracker_otel = UsageTracker(otel_meter=FakeMeter())
    ctx_otel = make_context()
    result_otel = make_result()
    await tracker_otel.before_call(ctx_otel)
    await tracker_otel.after_call(ctx_otel, result_otel)  # should NOT raise
    test("OTel emission failure: non-fatal, result returned", True)
    test("OTel emission failure: EMITTED decision still appended",
         any(d.action == "EMITTED" for d in ctx_otel.plugin_decisions))


# ─── AuditLogger Tests ────────────────────────────────────────────────────────

async def run_audit_tests():

    section("AuditLogger — happy path: WAL write + emit")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wal = NoWAL()
        audit = AuditLogger(
            wal=wal,
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    ctx = make_context()
    result = make_result()

    await audit.before_call(ctx)
    test("before_call: wal_id stored on ctx", hasattr(ctx, "_wal_id"))
    test("before_call: WAL_WRITTEN decision appended",
         any(d.action == "WAL_WRITTEN" for d in ctx.plugin_decisions))
    test("before_call: WAL has 1 unshipped entry",
         len(await wal.get_unshipped()) == 1)

    await audit.after_call(ctx, result)
    test("after_call: EMITTED decision appended",
         any(d.action == "EMITTED" for d in ctx.plugin_decisions))
    test("after_call: WAL entry marked shipped",
         len(await wal.get_unshipped()) == 0)
    test("after_call: result returned unchanged", True)


    section("AuditLogger — WAL failure blocks the call")

    class BrokenWAL(AuditWAL):
        async def write(self, record):
            raise IOError("Disk full")
        async def update(self, wal_id, outcome, result, completed_at): pass
        async def mark_shipped(self, wal_id): pass
        async def get_unshipped(self): return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit_broken_wal = AuditLogger(
            wal=BrokenWAL(),
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    ctx_broken_wal = make_context()
    try:
        await audit_broken_wal.before_call(ctx_broken_wal)
        test("WAL write failure should raise AuditBlocked", False)
    except AuditBlocked as e:
        test("WAL write failure raises AuditBlocked", True)
        test("AuditBlocked reason mentions WAL", "WAL" in e.reason)


    section("AuditLogger — RedactionPolicy failure blocks the call (C-5)")

    class BrokenRedaction(RedactionPolicy):
        def redact(self, record: AuditRecord) -> AuditRecord:
            raise RuntimeError("Redaction engine crashed")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit_broken_redact = AuditLogger(
            wal=NoWAL(),
            redaction_policy=BrokenRedaction(),
        )

    ctx_broken_redact = make_context()
    try:
        await audit_broken_redact.before_call(ctx_broken_redact)
        test("RedactionPolicy failure should raise AuditBlocked", False)
    except AuditBlocked as e:
        test("RedactionPolicy failure raises AuditBlocked (C-5 enforced)", True)
        test("AuditBlocked reason mentions redaction", "Redaction" in e.reason)


    section("AuditLogger — record contains expected fields")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wal_inspect = NoWAL()
        audit_inspect = AuditLogger(
            wal=wal_inspect,
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    ctx_inspect = make_context()
    result_inspect = make_result()
    await audit_inspect.before_call(ctx_inspect)

    unshipped = await wal_inspect.get_unshipped()
    test("WAL has 1 entry before tool executes", len(unshipped) == 1)

    wal_id, partial_record = unshipped[0]
    test("partial record: request_id matches",
         partial_record.request_id == ctx_inspect.request_id)
    test("partial record: tenant_id matches", partial_record.tenant_id == "tenant_a")
    test("partial record: function_name matches",
         partial_record.function_name == "get_contract")
    test("partial record: record_hash is populated",
         bool(partial_record.record_hash))

    await audit_inspect.after_call(ctx_inspect, result_inspect)
    test("after_call: WAL shipped (0 unshipped)", len(await wal_inspect.get_unshipped()) == 0)


    section("AuditLogger — record_hash tamper detection")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wal_hash = NoWAL()
        audit_hash = AuditLogger(
            wal=wal_hash,
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    ctx_hash = make_context()
    await audit_hash.before_call(ctx_hash)

    unshipped = await wal_hash.get_unshipped()
    _, record = unshipped[0]
    original_hash = record.record_hash

    test("record_hash is non-empty", bool(original_hash))
    test("record_hash verify passes on unmodified record",
         record.verify_hash())

    # Tamper with a field
    record.tenant_id = "TAMPERED"
    test("record_hash verify fails after tampering",
         not record.verify_hash())


    section("AuditLogger — redaction applied before WAL write (C-5)")

    class RedactSSN(RedactionPolicy):
        """Redacts ssn field from raw_arguments."""
        def redact(self, record: AuditRecord) -> AuditRecord:
            import copy, dataclasses
            new_args = dict(record.raw_arguments)
            if "ssn" in new_args:
                new_args["ssn"] = "[REDACTED]"
            return dataclasses.replace(record, raw_arguments=new_args)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wal_redact = NoWAL()
        audit_redact = AuditLogger(wal=wal_redact, redaction_policy=RedactSSN())

    ctx_redact = make_context()
    ctx_redact.raw_arguments = {"ssn": "123-45-6789", "contract_id": "CT-001"}
    ctx_redact.coerced_arguments = ctx_redact.raw_arguments.copy()
    await audit_redact.before_call(ctx_redact)

    unshipped = await wal_redact.get_unshipped()
    _, redacted_record = unshipped[0]
    test("SSN redacted in WAL record",
         redacted_record.raw_arguments.get("ssn") == "[REDACTED]")
    test("non-sensitive field preserved",
         redacted_record.raw_arguments.get("contract_id") == "CT-001")


    section("AuditLogger — WAL update failure is non-fatal")

    class UpdateFailWAL(AuditWAL):
        def __init__(self):
            self._written = {}
        async def write(self, record):
            wal_id = f"wal-{uuid.uuid4()}"
            self._written[wal_id] = record
            return wal_id
        async def update(self, wal_id, outcome, result, completed_at):
            raise IOError("Update failed")  # fire and forget — non-fatal
        async def mark_shipped(self, wal_id): pass
        async def get_unshipped(self): return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit_update_fail = AuditLogger(
            wal=UpdateFailWAL(),
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    ctx_update = make_context()
    result_update = make_result()
    await audit_update_fail.before_call(ctx_update)
    await audit_update_fail.after_call(ctx_update, result_update)  # should NOT raise
    test("WAL update failure: non-fatal, result returned", True)
    test("after_call: EMITTED decision still appended",
         any(d.action == "EMITTED" for d in ctx_update.plugin_decisions))


    section("AuditLogger — replay_unshipped on startup")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wal_replay = NoWAL()
        audit_replay = AuditLogger(
            wal=wal_replay,
            redaction_policy=NoRedactionPolicy(suppress_warning=True),
        )

    # Write two partial records (simulating crash before after_call)
    ctx_r1 = make_context()
    ctx_r2 = make_context()
    await audit_replay.before_call(ctx_r1)
    await audit_replay.before_call(ctx_r2)

    unshipped_before = await wal_replay.get_unshipped()
    test("2 unshipped entries before replay", len(unshipped_before) == 2)

    # Replay — should ship both
    shipped = await audit_replay.replay_unshipped()
    test("replay_unshipped returns count of shipped entries", shipped == 2)

    unshipped_after = await wal_replay.get_unshipped()
    test("0 unshipped entries after replay", len(unshipped_after) == 0)


asyncio.run(run_usage_tests())
asyncio.run(run_audit_tests())

print(f"\n{'═' * 60}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'═' * 60}\n")

if failed > 0:
    sys.exit(1)
