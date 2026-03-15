"""
ferrata/tests/test_schema_validator.py

Ferrata — SchemaValidator Tests

Run from the project root:
    python3 tests/test_schema_validator.py
"""

import asyncio
import json
import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.models import (
    CallContext,
    CallResult,
    RankedTool,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.plugins.interfaces import InputSanitizer
from ferrata.plugins.schema_validator import (
    SchemaValidator,
    ISO8601DateValidator,
    USDateValidator,
    EUDateValidator,
    UnixTimestampValidator,
    BooleanCoercionValidator,
    NullRejectionValidator,
    _builtin_coerce,
    _find_tool,
    _make_error_dict,
)
from ferrata.core.models import SanitizationResult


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
    output_schema: dict | None = None,
    max_input_size_kb: int | None = None,
    max_output_size_kb: int | None = None,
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
        output_schema=output_schema,
        owner="test",
        tenant_ids=("tenant_a",),
    )
    if max_input_size_kb is not None:
        tool = dataclasses.replace(tool, max_input_size_kb=max_input_size_kb)
    if max_output_size_kb is not None:
        tool = dataclasses.replace(tool, max_output_size_kb=max_output_size_kb)
    return tool

def make_context(
    tool_name: str = "get_contract",
    args: dict | None = None,
    tool: ToolDefinition | None = None,
    options: RequestOptions | None = None,
) -> CallContext:
    the_tool = tool or make_tool(tool_name)
    ctx = CallContext(
        tenant_id="tenant_a",
        user_id=None,
        request_id=str(uuid.uuid4()),
        message="call the tool",
        tool_call=ToolCall(name=tool_name, args=args or {}, id="call-1"),
        options=options or RequestOptions(),
        routing_context=None,
    )
    ctx.all_tenant_tools = [the_tool]
    ctx.selected_tools = [RankedTool(tool=the_tool, similarity_score=0.9, rank=1)]
    return ctx

def make_result(raw_result: object = None) -> CallResult:
    result = CallResult(request_id="req-1")
    result.raw_result = raw_result
    return result


# ─── Built-in TypeValidator tests ────────────────────────────────────────────

section("ISO8601DateValidator")

v = ISO8601DateValidator()
test("can_handle date format schema", v.can_handle({"type": "string", "format": "date"}))
test("can_handle rejects non-date schema", not v.can_handle({"type": "string"}))
test("valid ISO date passes", v.validate("2024-01-31")[0])
test("transform strips whitespace", v.transform("  2024-01-31  ") == "2024-01-31")
test("ambiguous US date fails", not v.validate("01/31/2024")[0])
test("error message mentions ISO 8601", "ISO 8601" in v.validate("01/31/2024")[1][0])
test("invalid month fails", not v.validate("2024-13-01")[0])
test("non-string fails", not v.validate(20240131)[0])


section("USDateValidator")

v = USDateValidator()
test("can_handle us_date schema", v.can_handle({"x-ferrata-validator": "us_date"}))
test("can_handle rejects other schemas", not v.can_handle({"type": "string"}))
test("valid US date passes", v.validate("01/31/2024")[0])
test("transforms to ISO 8601", v.transform("01/31/2024") == "2024-01-31")
test("single-digit month/day works", v.validate("1/5/2024")[0])
test("single-digit transforms correctly", v.transform("1/5/2024") == "2024-01-05")
test("EU date format fails for US validator", not v.validate("31/01/2024")[0])
test("non-string fails", not v.validate(20240131)[0])


section("EUDateValidator")

v = EUDateValidator()
test("can_handle eu_date schema", v.can_handle({"x-ferrata-validator": "eu_date"}))
test("valid EU date passes", v.validate("31/01/2024")[0])
test("transforms to ISO 8601", v.transform("31/01/2024") == "2024-01-31")
test("US date format fails for EU validator", not v.validate("01/31/2024")[0])


section("UnixTimestampValidator")

v = UnixTimestampValidator()
test("can_handle unix_timestamp schema",
     v.can_handle({"type": "integer", "x-ferrata-validator": "unix_timestamp"}))
test("valid timestamp passes", v.validate(1706745600)[0])
test("zero is valid (epoch)", v.validate(0)[0])
test("negative fails", not v.validate(-1)[0])
test("far future fails", not v.validate(9999999999)[0])
test("error mentions milliseconds for far future",
     "millisecond" in v.validate(9999999999)[1][0])
test("float fails", not v.validate(1706745600.5)[0])
test("transform returns value unchanged", v.transform(1706745600) == 1706745600)


section("BooleanCoercionValidator")

v = BooleanCoercionValidator()
test("can_handle boolean schema", v.can_handle({"type": "boolean"}))
test("True passes", v.validate(True)[0])
test("False passes", v.validate(False)[0])
test("'true' string passes", v.validate("true")[0])
test("'false' string passes", v.validate("false")[0])
test("'1' string passes", v.validate("1")[0])
test("'yes' passes", v.validate("yes")[0])
test("'no' passes", v.validate("no")[0])
test("integer 1 passes", v.validate(1)[0])
test("integer 0 passes", v.validate(0)[0])
test("'maybe' fails", not v.validate("maybe")[0])
test("transform 'true' → True", v.transform("true") == True)
test("transform 'false' → False", v.transform("false") == False)
test("transform 'yes' → True", v.transform("yes") == True)
test("transform True → True (no-op)", v.transform(True) == True)


section("NullRejectionValidator")

v = NullRejectionValidator()
test("None fails", not v.validate(None)[0])
test("empty string fails", not v.validate("")[0])
test("whitespace-only fails", not v.validate("   ")[0])
test("valid string passes", v.validate("hello")[0])
test("zero integer passes", v.validate(0)[0])
test("False passes (falsy but not null)", v.validate(False)[0])
test("can_handle always returns False (explicit-only)", not v.can_handle({}))


section("_builtin_coerce — Level 3 coercion")

test("string: strips whitespace", _builtin_coerce("f", {"type": "string"}, "  hi  ", True)[0] == "hi")
test("integer: coerces numeric string", _builtin_coerce("f", {"type": "integer"}, "42", True)[0] == 42)
test("number: coerces float string", _builtin_coerce("f", {"type": "number"}, "3.14", True)[0] == 3.14)
test("integer: non-numeric fails", _builtin_coerce("f", {"type": "integer"}, "abc", True)[1] != [])
test("integer: no coerce in strict mode", _builtin_coerce("f", {"type": "integer"}, "42", False)[1] != [])
test("array: list passes", _builtin_coerce("f", {"type": "array"}, [1, 2], True)[0] == [1, 2])
test("array: non-list fails", _builtin_coerce("f", {"type": "array"}, "not-a-list", True)[1] != [])
test("object: dict passes", _builtin_coerce("f", {"type": "object"}, {"k": "v"}, True)[0] == {"k": "v"})
test("no type declared: passes through", _builtin_coerce("f", {}, "anything", True)[0] == "anything")


# ─── SchemaValidator integration tests ───────────────────────────────────────

async def run_async_tests():

    section("SchemaValidator before_call — happy path, no schema")

    sv = SchemaValidator()
    ctx = make_context(args={"contract_id": "CT-001"})
    await sv.before_call(ctx)

    test("empty schema: validation_errors is empty", ctx.validation_errors == [])
    test("empty schema: coerced_arguments populated", ctx.coerced_arguments is not None)
    test("empty schema: raw_arguments is deep copy", ctx.raw_arguments == {"contract_id": "CT-001"})
    test("empty schema: decision appended", len(ctx.plugin_decisions) == 1)
    test("empty schema: decision action is VALIDATED",
         ctx.plugin_decisions[0].action == "VALIDATED")


    section("SchemaValidator before_call — type coercion")

    schema = {
        "properties": {
            "start_date": {"type": "string", "format": "date"},
            "count":      {"type": "integer"},
            "active":     {"type": "boolean"},
        },
        "required": ["start_date"]
    }
    tool = make_tool(schema=schema)

    # Valid values — no coercion needed
    ctx_valid = make_context(args={"start_date": "2024-01-31", "count": 5, "active": True}, tool=tool)
    sv_coerce = SchemaValidator()
    await sv_coerce.before_call(ctx_valid)
    test("all valid values: no errors", ctx_valid.validation_errors == [])
    test("date passes ISO8601 validator", ctx_valid.coerced_arguments["start_date"] == "2024-01-31")

    # Boolean coercion: "true" → True
    ctx_bool = make_context(args={"start_date": "2024-01-31", "active": "true"}, tool=tool)
    await sv_coerce.before_call(ctx_bool)
    test("'true' string coerced to bool True",
         ctx_bool.coerced_arguments.get("active") == True)

    # Integer coercion: "42" → 42
    ctx_int = make_context(args={"start_date": "2024-01-31", "count": "42"}, tool=tool)
    await sv_coerce.before_call(ctx_int)
    test("'42' string coerced to int 42",
         ctx_int.coerced_arguments.get("count") == 42)


    section("SchemaValidator before_call — validation failures")

    # Invalid date — ambiguous format
    ctx_bad_date = make_context(args={"start_date": "01/31/2024"}, tool=tool)
    await sv_coerce.before_call(ctx_bad_date)
    test("ambiguous date: validation_errors populated",
         len(ctx_bad_date.validation_errors) > 0)
    test("ambiguous date: decision action is REJECTED",
         ctx_bad_date.plugin_decisions[0].action == "REJECTED")
    test("ambiguous date: validation_result contains ferrata_validation_error key",
         ctx_bad_date.validation_result.get("ferrata_validation_error") == True)
    test("ambiguous date: hint in validation_result",
         "hint" in ctx_bad_date.validation_result)
    test("ambiguous date: coerced_arguments equals raw_arguments on failure",
         ctx_bad_date.coerced_arguments == ctx_bad_date.raw_arguments)

    # Missing required field
    ctx_missing = make_context(args={"count": 5}, tool=tool)  # missing start_date
    await sv_coerce.before_call(ctx_missing)
    test("missing required field: validation fails",
         len(ctx_missing.validation_errors) > 0)
    test("missing required field: error mentions field name",
         any("start_date" in e for e in ctx_missing.validation_errors))

    # Required field is null
    ctx_null = make_context(args={"start_date": None}, tool=tool)
    await sv_coerce.before_call(ctx_null)
    test("null required field: validation fails",
         len(ctx_null.validation_errors) > 0)

    # Required field is empty string
    ctx_empty = make_context(args={"start_date": ""}, tool=tool)
    await sv_coerce.before_call(ctx_empty)
    test("empty string required field: validation fails",
         len(ctx_empty.validation_errors) > 0)


    section("SchemaValidator before_call — strict mode (coerce=False)")

    sv_strict = SchemaValidator(coerce=False)
    ctx_strict = make_context(args={"start_date": "2024-01-31", "count": "42"}, tool=tool)
    await sv_strict.before_call(ctx_strict)
    test("coerce=False: string '42' for integer fails validation",
         len(ctx_strict.validation_errors) > 0)
    test("coerce=False: error mentions the field",
         any("count" in e for e in ctx_strict.validation_errors))


    section("SchemaValidator before_call — tool not in selected_tools")

    sv_notfound = SchemaValidator()
    ctx_notfound = make_context(tool_name="nonexistent_tool", args={})
    # selected_tools only has "get_contract" — calling "nonexistent_tool"
    ctx_notfound.selected_tools = []
    await sv_notfound.before_call(ctx_notfound)
    test("tool not in context: decision is REJECTED",
         ctx_notfound.plugin_decisions[0].action == "REJECTED")
    test("tool not in context: error in validation_errors",
         len(ctx_notfound.validation_errors) > 0)


    section("SchemaValidator before_call — input size limit")

    sv_size = SchemaValidator(max_input_size_kb=1)
    big_args = {"data": "x" * 2000}  # ~2KB
    ctx_big = make_context(args=big_args)
    await sv_size.before_call(ctx_big)
    test("input > max_input_size_kb: decision is REJECTED",
         ctx_big.plugin_decisions[0].action == "REJECTED")
    test("input > max_input_size_kb: error mentions size",
         any("KB" in e for e in ctx_big.validation_errors))


    section("SchemaValidator before_call — InputSanitizer integration")

    class BlockSanitizer(InputSanitizer):
        async def sanitize(self, function_name: str, arguments: dict) -> SanitizationResult:
            return SanitizationResult(allowed=False, reason="SQL injection detected")

    class AllowSanitizer(InputSanitizer):
        async def sanitize(self, function_name: str, arguments: dict) -> SanitizationResult:
            return SanitizationResult(allowed=True)

    sv_blocked = SchemaValidator(input_sanitizer=BlockSanitizer())
    ctx_san = make_context(args={"contract_id": "CT-001"})
    await sv_blocked.before_call(ctx_san)
    test("sanitizer blocks: decision is REJECTED",
         ctx_san.plugin_decisions[0].action == "REJECTED")
    test("sanitizer blocks: error mentions sanitizer",
         any("sanitizer" in e.lower() for e in ctx_san.validation_errors))

    sv_allowed = SchemaValidator(input_sanitizer=AllowSanitizer())
    ctx_san_ok = make_context(args={"contract_id": "CT-001"})
    await sv_allowed.before_call(ctx_san_ok)
    test("sanitizer allows: decision is VALIDATED",
         ctx_san_ok.plugin_decisions[0].action == "VALIDATED")


    section("SchemaValidator before_call — raw_arguments is a deep copy")

    sv_copy = SchemaValidator()
    original_args = {"contract_id": "CT-001", "nested": {"key": "value"}}
    ctx_copy = make_context(args=original_args)
    await sv_copy.before_call(ctx_copy)

    # Mutate original — raw_arguments should not be affected
    original_args["nested"]["key"] = "MUTATED"
    test("raw_arguments is independent deep copy (mutation check)",
         ctx_copy.raw_arguments["nested"]["key"] == "value")


    section("SchemaValidator before_call — custom validator registration")

    from ferrata.plugins.interfaces import TypeValidator as TVBase

    class ContractIDValidator(TVBase):
        """Accepts contract IDs matching CT-NNNN pattern."""
        def can_handle(self, field_schema: dict) -> bool:
            return field_schema.get("x-ferrata-validator") == "contract_id"
        def validate(self, value) -> tuple[bool, list[str]]:
            import re
            if re.match(r"^CT-\d{4}$", str(value)):
                return True, []
            return False, [f"'{value}' is not a valid contract ID. Expected: CT-NNNN"]
        def transform(self, value):
            return value

    sv_custom = SchemaValidator(custom_validators=[("contract_id", ContractIDValidator())])
    custom_schema = {
        "properties": {
            "contract_id": {"type": "string", "x-ferrata-validator": "contract_id"}
        }
    }
    tool_custom = make_tool(schema=custom_schema)

    ctx_custom_ok = make_context(args={"contract_id": "CT-1234"}, tool=tool_custom)
    await sv_custom.before_call(ctx_custom_ok)
    test("custom validator: valid contract ID passes",
         ctx_custom_ok.plugin_decisions[0].action == "VALIDATED")

    ctx_custom_fail = make_context(args={"contract_id": "WRONG-123"}, tool=tool_custom)
    await sv_custom.before_call(ctx_custom_fail)
    test("custom validator: invalid contract ID rejected",
         ctx_custom_fail.plugin_decisions[0].action == "REJECTED")
    test("custom validator: error message from custom validator",
         any("CT-NNNN" in e for e in ctx_custom_fail.validation_errors))

    # Reserved name rejection
    try:
        SchemaValidator(custom_validators=[("boolean", ContractIDValidator())])
        test("reserved validator name should raise ValueError", False)
    except ValueError:
        test("reserved validator name raises ValueError", True)


    section("SchemaValidator after_call — output normalisation")

    sv_out = SchemaValidator()

    # dict result
    ctx_after = make_context()
    result_dict = make_result({"contract_id": "CT-001", "status": "active"})
    sv_out.after_call(ctx_after, result_dict)
    test("dict result serialised to JSON string",
         isinstance(result_dict.normalised_result, str))
    test("dict result: valid JSON",
         json.loads(result_dict.normalised_result)["contract_id"] == "CT-001")

    # str result passed through
    ctx_str = make_context()
    result_str = make_result("plain string result")
    sv_out.after_call(ctx_str, result_str)
    test("string result passed through as-is",
         result_str.normalised_result == "plain string result")

    # None result → empty string
    ctx_none = make_context()
    result_none = make_result(None)
    sv_out.after_call(ctx_none, result_none)
    test("None result → empty string", result_none.normalised_result == "")

    # Unexpected type → str() conversion
    ctx_type = make_context()
    result_type = make_result(12345)
    sv_out.after_call(ctx_type, result_type)
    test("integer result → str() conversion", result_type.normalised_result == "12345")


    section("SchemaValidator after_call — output truncation")

    sv_trunc = SchemaValidator(max_output_size_kb=1)  # 1KB limit
    ctx_trunc = make_context()
    big_result = make_result("x" * 2000)  # ~2KB
    sv_trunc.after_call(ctx_trunc, big_result)
    test("result > max_output_size_kb: was_truncated is True",
         big_result.was_truncated == True)
    test("truncated result ends with truncation notice",
         "[Result truncated" in big_result.normalised_result)
    test("truncated result is at most ~1KB + notice",
         len(big_result.normalised_result.encode()) < 2000)
    test("decision action is OUTPUT_TRUNCATED",
         ctx_trunc.plugin_decisions[0].action == "OUTPUT_TRUNCATED")

    # No truncation when within limit
    sv_notrunc = SchemaValidator(max_output_size_kb=10)
    ctx_notrunc = make_context()
    small_result = make_result("small result")
    sv_notrunc.after_call(ctx_notrunc, small_result)
    test("result within limit: was_truncated is False",
         small_result.was_truncated == False)
    test("result within limit: decision action is OUTPUT_VALIDATED",
         ctx_notrunc.plugin_decisions[0].action == "OUTPUT_VALIDATED")


    section("SchemaValidator after_call — per-tool output size limit")

    tool_with_limit = make_tool(max_output_size_kb=1)
    sv_tool_limit = SchemaValidator(max_output_size_kb=100)  # gateway=100KB, tool=1KB
    ctx_tool = make_context(tool=tool_with_limit)
    big_res = make_result("y" * 2000)
    sv_tool_limit.after_call(ctx_tool, big_res)
    test("per-tool limit (1KB) takes priority over gateway limit (100KB)",
         big_res.was_truncated == True)


    section("SchemaValidator — two decisions appended (before + after)")

    sv_both = SchemaValidator()
    ctx_both = make_context(args={"contract_id": "CT-001"})
    await sv_both.before_call(ctx_both)
    result_both = make_result({"status": "ok"})
    sv_both.after_call(ctx_both, result_both)
    test("two PluginDecisions appended total", len(ctx_both.plugin_decisions) == 2)
    test("first decision is input validation",
         ctx_both.plugin_decisions[0].plugin_name == "SchemaValidator")
    test("second decision is output validation",
         ctx_both.plugin_decisions[1].plugin_name == "SchemaValidator")
    test("first is VALIDATED, second is OUTPUT_VALIDATED",
         ctx_both.plugin_decisions[0].action == "VALIDATED"
         and ctx_both.plugin_decisions[1].action == "OUTPUT_VALIDATED")


asyncio.run(run_async_tests())

print(f"\n{'═' * 60}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'═' * 60}\n")

if failed > 0:
    sys.exit(1)
