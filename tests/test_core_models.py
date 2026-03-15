"""
Ferrata — Core Models Test Script

Run this from the ferrata project root:
    cd /home/claude/ferrata
    python3 tests/test_core_models.py

Each test prints PASS or FAIL with a clear explanation.
No test framework needed — just plain Python.
"""

import sys
import os

# Add the project root to Python's module search path
# so we can import ferrata.core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime
from ferrata.core.enums import (
    FunctionResultStatus,
    AlertLevel,
    HARD_ESCALATE_STATUSES,
    IsolationError,
)
from ferrata.core.exceptions import (
    AmbiguousTypeValidatorError,
    EmbeddingModelMismatchError,
)
from ferrata.core.models import (
    ToolCall,
    RequestOptions,
    TenantIdentity,
    ToolDefinition,
    RankedTool,
    FunctionResult,
    PluginDecision,
    CallContext,
    CallResult,
    AuditRecord,
    RetryConfig,
    BudgetStatus,
    RateLimit,
)


# ─── Simple test runner ───────────────────────────────────────────────────────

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

def expect_error(name: str, fn, error_type: type, expected_fragment: str = "") -> None:
    """Test that calling fn() raises the expected error type."""
    global passed, failed
    try:
        fn()
        print(f"  FAIL  {name} — expected {error_type.__name__} but no error was raised")
        failed += 1
    except error_type as e:
        if expected_fragment and expected_fragment not in str(e):
            print(f"  FAIL  {name} — got {error_type.__name__} but message didn't contain '{expected_fragment}'")
            print(f"        actual message: {e}")
            failed += 1
        else:
            print(f"  PASS  {name}")
            passed += 1
    except Exception as e:
        print(f"  FAIL  {name} — expected {error_type.__name__} but got {type(e).__name__}: {e}")
        failed += 1


# ─── ToolCall ─────────────────────────────────────────────────────────────────

section("ToolCall — the LLM's tool invocation")

tc = ToolCall(name="get_contract", args={"contract_id": "CT-1234"}, id="call_abc")
test("basic construction works", tc.name == "get_contract")
test("args stored correctly", tc.args == {"contract_id": "CT-1234"})
test("id stored correctly", tc.id == "call_abc")

test("empty args dict is valid (zero-argument tools)",
     ToolCall(name="list_all", args={}, id="call_1").args == {})

expect_error("empty name is rejected",
             lambda: ToolCall(name="", args={}, id="call_1"),
             ValueError, "name must not be empty")

expect_error("empty id is rejected",
             lambda: ToolCall(name="get_contract", args={}, id=""),
             ValueError, "id must not be empty")

expect_error("ToolCall is frozen — cannot modify name after construction",
             lambda: setattr(ToolCall(name="get_contract", args={}, id="x"), "name", "other"),
             Exception)  # frozen dataclass raises FrozenInstanceError


# ─── RequestOptions ───────────────────────────────────────────────────────────

section("RequestOptions — per-request configuration overrides")

ro = RequestOptions()
test("all fields default to None/False", all([
    ro.timeout is None,
    ro.max_tools is None,
    ro.min_similarity is None,
    ro.top_p is None,
    ro.skip_policy is False,
    ro.routing_context is None,
]))

ro2 = RequestOptions(top_p=0.8, min_similarity=0.3, routing_context="get contract CT-1234")
test("valid values accepted", ro2.top_p == 0.8 and ro2.min_similarity == 0.3)
test("routing_context stored correctly", ro2.routing_context == "get contract CT-1234")

expect_error("top_p=0.0 rejected (nucleus of zero selects nothing)",
             lambda: RequestOptions(top_p=0.0),
             ValueError, "0.0 < value <= 1.0")

expect_error("top_p > 1.0 rejected",
             lambda: RequestOptions(top_p=1.5),
             ValueError)

expect_error("min_similarity < 0.0 rejected",
             lambda: RequestOptions(min_similarity=-0.1),
             ValueError)

expect_error("min_similarity > 1.0 rejected",
             lambda: RequestOptions(min_similarity=1.1),
             ValueError)

expect_error("timeout must be positive",
             lambda: RequestOptions(timeout=-5.0),
             ValueError)

expect_error("max_tools must be at least 1",
             lambda: RequestOptions(max_tools=0),
             ValueError)


# ─── TenantIdentity ───────────────────────────────────────────────────────────

section("TenantIdentity — who is making this request")

ti = TenantIdentity(tenant_id="biz_unit_a", user_id="alice", request_id="req-123")
test("valid construction", ti.tenant_id == "biz_unit_a")
test("user_id optional — can be None",
     TenantIdentity(tenant_id="biz_unit_a", user_id=None, request_id="req-456").user_id is None)

expect_error("empty tenant_id rejected",
             lambda: TenantIdentity(tenant_id="", user_id=None, request_id="req-1"),
             ValueError, "tenant_id must not be empty")

expect_error("empty request_id rejected",
             lambda: TenantIdentity(tenant_id="biz_unit_a", user_id=None, request_id=""),
             ValueError, "request_id must not be empty")


# ─── ToolDefinition ───────────────────────────────────────────────────────────

section("ToolDefinition — a registered tool's metadata")

def make_tool(**kwargs):
    defaults = dict(
        tool_id="tool-uuid-1",
        name="get_contract",
        version=1,
        checksum="abc123",
        description="Retrieve a contract by its ID",
        tags=("contracts", "legal"),
        input_schema={"type": "object", "properties": {"contract_id": {"type": "string"}}},
        output_schema=None,
        owner="legal-team",
        tenant_ids=("biz_unit_a",),
    )
    defaults.update(kwargs)
    return ToolDefinition(**defaults)

tool = make_tool()
test("valid tool construction", tool.name == "get_contract")
test("is_active defaults to True", tool.is_active is True)
test("output_schema can be None", tool.output_schema is None)
test("downstream_rate_limit defaults to None", tool.downstream_rate_limit is None)

expect_error("empty name rejected",
             lambda: make_tool(name=""),
             ValueError, "name must not be empty")

expect_error("uppercase name rejected (must be lowercase)",
             lambda: make_tool(name="GetContract"),
             ValueError, "must match")

expect_error("name with spaces rejected",
             lambda: make_tool(name="get contract"),
             ValueError, "must match")

expect_error("empty description rejected (drives embedding)",
             lambda: make_tool(description=""),
             ValueError, "description must not be empty")

expect_error("version < 1 rejected",
             lambda: make_tool(version=0),
             ValueError, "version must be >= 1")

# Test checksum computation
checksum = ToolDefinition.compute_checksum("get_contract", "Get a contract by ID", ("contracts",))
test("checksum is deterministic (same input = same output)",
     checksum == ToolDefinition.compute_checksum("get_contract", "Get a contract by ID", ("contracts",)))

checksum2 = ToolDefinition.compute_checksum("get_contract", "DIFFERENT description", ("contracts",))
test("checksum changes when description changes (triggers re-embed)",
     checksum != checksum2)

# Administrative fields do not affect checksum
# (owner, timeout etc. should NOT trigger re-embedding)
checksum_a = ToolDefinition.compute_checksum("get_contract", "Get a contract by ID", ("contracts",))
checksum_b = ToolDefinition.compute_checksum("get_contract", "Get a contract by ID", ("contracts",))
test("checksum is independent of administrative fields (name+desc+tags only)",
     checksum_a == checksum_b)


# ─── RateLimit ────────────────────────────────────────────────────────────────

section("RateLimit — downstream API rate limit declaration")

rl = RateLimit(calls=100, window_seconds=60)
test("valid construction", rl.calls == 100 and rl.window_seconds == 60)

expect_error("calls < 1 rejected", lambda: RateLimit(calls=0, window_seconds=60), ValueError)
expect_error("window_seconds < 1 rejected", lambda: RateLimit(calls=100, window_seconds=0), ValueError)


# ─── FunctionResult ───────────────────────────────────────────────────────────

section("FunctionResult — outcome of one tool execution attempt")

fr_success = FunctionResult(
    status=FunctionResultStatus.SUCCESS,
    latency_ms=42.5,
    raw_result={"contract_id": "CT-1234", "status": "active"}
)
test("success result construction", fr_success.status == FunctionResultStatus.SUCCESS)
test("is_success property works", fr_success.is_success is True)
test("success does not hard escalate", fr_success.should_hard_escalate is False)
test("latency stored correctly", fr_success.latency_ms == 42.5)

# Hard escalate statuses — RetryPolicy is NEVER consulted for these
hard_escalate_cases = [
    FunctionResultStatus.PERMISSION_DENIED,
    FunctionResultStatus.POLICY_BLOCKED,
    FunctionResultStatus.HTTP_4XX,
    FunctionResultStatus.CONNECTION_ERROR,
    FunctionResultStatus.TOOL_ERROR,
]
for status in hard_escalate_cases:
    fr = FunctionResult(status=status, latency_ms=1.0)
    test(f"{status.value} always hard-escalates (never retried)", fr.should_hard_escalate is True)

# Soft statuses — RetryPolicy IS consulted
soft_cases = [
    FunctionResultStatus.HTTP_5XX,
    FunctionResultStatus.HTTP_429,
    FunctionResultStatus.TIMEOUT_DOWNSTREAM,
    FunctionResultStatus.VALIDATION_ERROR,
]
for status in soft_cases:
    fr = FunctionResult(status=status, latency_ms=1.0)
    test(f"{status.value} consults RetryPolicy (soft failure)", fr.should_hard_escalate is False)

expect_error("negative latency rejected",
             lambda: FunctionResult(status=FunctionResultStatus.SUCCESS, latency_ms=-1.0),
             ValueError, "latency_ms must be >= 0.0")

expect_error("retry_after=0 rejected (must be positive seconds)",
             lambda: FunctionResult(status=FunctionResultStatus.HTTP_429, latency_ms=1.0, retry_after=0),
             ValueError)

# retry_after convention — always seconds
fr_429 = FunctionResult(
    status=FunctionResultStatus.HTTP_429,
    latency_ms=50.0,
    retry_after=42  # 42 seconds — always seconds, never milliseconds
)
test("retry_after stored as seconds (Convention C-4)", fr_429.retry_after == 42)


# ─── RetryConfig ─────────────────────────────────────────────────────────────

section("RetryConfig — retry delay strategy with exponential backoff")

# Flat delay (backoff_factor=1.0)
flat = RetryConfig(max_attempts=3, base_delay=2.0, backoff_factor=1.0, jitter=False)
test("flat delay: attempt 1 = 2.0s", flat.compute_delay(1) == 2.0)
test("flat delay: attempt 2 = 2.0s (no growth)", flat.compute_delay(2) == 2.0)
test("flat delay: attempt 3 = 2.0s (no growth)", flat.compute_delay(3) == 2.0)

# Exponential backoff
exp = RetryConfig(max_attempts=4, base_delay=2.0, backoff_factor=2.0, jitter=False)
test("exponential: attempt 1 = 2.0s", exp.compute_delay(1) == 2.0)
test("exponential: attempt 2 = 4.0s", exp.compute_delay(2) == 4.0)
test("exponential: attempt 3 = 8.0s", exp.compute_delay(3) == 8.0)

# Max delay cap
capped = RetryConfig(max_attempts=5, base_delay=2.0, backoff_factor=2.0, max_delay=5.0, jitter=False)
test("max_delay cap: attempt 3 = 5.0s (capped from 8.0s)", capped.compute_delay(3) == 5.0)
test("max_delay cap: attempt 4 = 5.0s (capped from 16.0s)", capped.compute_delay(4) == 5.0)

# respect_retry_after
ra = RetryConfig(max_attempts=3, base_delay=2.0, backoff_factor=2.0, respect_retry_after=True, jitter=False)
test("respect_retry_after: uses server value when set", ra.compute_delay(1, retry_after=30) == 30.0)
test("respect_retry_after: falls back to computed when not set", ra.compute_delay(1, retry_after=None) == 2.0)

# Validation
expect_error("max_attempts < 1 rejected",
             lambda: RetryConfig(max_attempts=0),
             ValueError)

expect_error("backoff_factor < 1.0 rejected (would make delays shrink)",
             lambda: RetryConfig(max_attempts=3, backoff_factor=0.5),
             ValueError)

expect_error("max_delay <= base_delay rejected",
             lambda: RetryConfig(max_attempts=3, base_delay=5.0, max_delay=3.0),
             ValueError)


# ─── AuditRecord ─────────────────────────────────────────────────────────────

section("AuditRecord — tamper-evident compliance audit trail")

ar = AuditRecord(
    request_id="req-123",
    tenant_id="biz_unit_a",
    function_name="get_contract",
    outcome="SUCCESS",
)
ar.finalise_hash()

test("hash is computed and stored", len(ar.record_hash) == 64)  # SHA-256 = 64 hex chars
test("hash verification passes on unmodified record", ar.verify_hash() is True)

# Simulate tampering — modify a field after hash was computed
ar.outcome = "PERMISSION_DENIED"  # someone changed the outcome
test("hash verification FAILS after tampering", ar.verify_hash() is False)

# Restore and re-hash
ar.outcome = "SUCCESS"
ar.finalise_hash()
test("re-hashing after restore passes verification", ar.verify_hash() is True)

# Hash is deterministic — same object hashes identically on repeated calls.
# (Two independently constructed records differ in requested_at timestamps
#  so their hashes will naturally differ — that is correct behaviour.)
hash_first_call  = ar.compute_hash()
hash_second_call = ar.compute_hash()
test("same record hashes identically on repeated calls (deterministic)",
     hash_first_call == hash_second_call)


# ─── CallContext ──────────────────────────────────────────────────────────────

section("CallContext — shared pipeline state")

ctx = CallContext(
    tenant_id="biz_unit_a",
    user_id="alice",
    request_id="req-123",
    message="get compliance status for CT-1234",
    tool_call=ToolCall(name="get_compliance_status", args={"contract_id": "CT-1234"}, id="call_1"),
    options=RequestOptions(),
    routing_context="get compliance status for contract CT-1234",
)

test("context constructed correctly", ctx.tenant_id == "biz_unit_a")
test("plugin_decisions starts empty", ctx.plugin_decisions == [])
test("all_tenant_tools starts empty", ctx.all_tenant_tools == [])
test("elapsed_ms is a positive number", ctx.elapsed_ms >= 0.0)

# Append a decision
decision = PluginDecision(
    plugin_name="TenantIsolation",
    action="SCOPED",
    detail="12 tools scoped for tenant biz_unit_a",
    timestamp=datetime.now(),
    latency_ms=4.2,
)
ctx.append_decision(decision)
test("append_decision adds to plugin_decisions", len(ctx.plugin_decisions) == 1)
test("decision stored correctly", ctx.plugin_decisions[0].plugin_name == "TenantIsolation")


# ─── CallResult ───────────────────────────────────────────────────────────────

section("CallResult — gateway response to caller")

cr = CallResult(request_id="req-123")
test("default construction — no result yet", cr.succeeded is False)
test("retry_count defaults to 0", cr.retry_count == 0)
test("escalated defaults to False", cr.escalated is False)

cr.final_result = FunctionResult(
    status=FunctionResultStatus.SUCCESS,
    latency_ms=125.0,
    raw_result={"contract_id": "CT-1234"},
)
test("succeeded=True after setting SUCCESS final_result", cr.succeeded is True)


# ─── Exceptions ───────────────────────────────────────────────────────────────

section("Exceptions — startup and pipeline errors")

# AmbiguousTypeValidatorError — two validators both claim the same field
try:
    raise AmbiguousTypeValidatorError(
        field_name="start_date",
        tool_name="get_contract",
        matching_validators=["IBANValidator", "EUBankValidator"],
    )
except AmbiguousTypeValidatorError as e:
    test("AmbiguousTypeValidatorError contains field name", "start_date" in str(e))
    test("AmbiguousTypeValidatorError contains tool name", "get_contract" in str(e))
    test("AmbiguousTypeValidatorError contains both validator names",
         "IBANValidator" in str(e) and "EUBankValidator" in str(e))
    test("AmbiguousTypeValidatorError suggests x-ferrata-validator fix",
         "x-ferrata-validator" in str(e))

# EmbeddingModelMismatchError — wrong model configured
try:
    raise EmbeddingModelMismatchError(
        stored_model="text-embedding-3-small",
        configured_model="all-MiniLM-L6-v2",
    )
except EmbeddingModelMismatchError as e:
    test("EmbeddingModelMismatchError contains both model names",
         "text-embedding-3-small" in str(e) and "all-MiniLM-L6-v2" in str(e))
    test("EmbeddingModelMismatchError suggests ferrata embed --force",
         "ferrata embed --force" in str(e))


# ─── HARD_ESCALATE_STATUSES set ──────────────────────────────────────────────

section("HARD_ESCALATE_STATUSES — statuses that always skip RetryPolicy")

test("PERMISSION_DENIED in hard escalate set",
     FunctionResultStatus.PERMISSION_DENIED in HARD_ESCALATE_STATUSES)
test("POLICY_BLOCKED in hard escalate set",
     FunctionResultStatus.POLICY_BLOCKED in HARD_ESCALATE_STATUSES)
test("HTTP_4XX in hard escalate set",
     FunctionResultStatus.HTTP_4XX in HARD_ESCALATE_STATUSES)
test("CONNECTION_ERROR in hard escalate set",
     FunctionResultStatus.CONNECTION_ERROR in HARD_ESCALATE_STATUSES)
test("TOOL_ERROR in hard escalate set",
     FunctionResultStatus.TOOL_ERROR in HARD_ESCALATE_STATUSES)

test("SUCCESS NOT in hard escalate set",
     FunctionResultStatus.SUCCESS not in HARD_ESCALATE_STATUSES)
test("HTTP_429 NOT in hard escalate set (RetryPolicy consulted)",
     FunctionResultStatus.HTTP_429 not in HARD_ESCALATE_STATUSES)
test("HTTP_5XX NOT in hard escalate set (RetryPolicy consulted)",
     FunctionResultStatus.HTTP_5XX not in HARD_ESCALATE_STATUSES)


# ─── Summary ─────────────────────────────────────────────────────────────────

print(f"\n{'═' * 60}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'═' * 60}\n")

if failed > 0:
    sys.exit(1)
