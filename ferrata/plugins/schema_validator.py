"""
ferrata/plugins/schema_validator.py

Ferrata — Plugin 3: SchemaValidator

Validates and coerces inbound tool arguments (before_call),
and validates / size-limits outbound tool results (after_call).

This is the only plugin with meaningful work on both hooks.
It is also fully stateless — no DB, cache, or API calls.

Spec reference: Document 2 (Plugin Spec), Section 3.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
import warnings
from datetime import datetime
from typing import Any

from ferrata.core.enums import ValidationError as ValidationErrorCode
from ferrata.core.models import (
    CallContext,
    CallResult,
    PluginDecision,
    SanitizationResult,
    ToolDefinition,
)
from ferrata.plugins.interfaces import InputSanitizer, TypeValidator

logger = logging.getLogger(__name__)

# ─── Built-in TypeValidators ──────────────────────────────────────────────────

class ISO8601DateValidator(TypeValidator):
    """
    Handles: {"type": "string", "format": "date"}
    Accepts: YYYY-MM-DD (ISO 8601 date format only)
    Rejects: ambiguous formats like 01/02/2024 with a clear explanation.
    Reserved name: "iso8601_date"
    """

    # Strict ISO 8601 date: YYYY-MM-DD
    _PATTERN = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")

    def can_handle(self, field_schema: dict) -> bool:
        return (
            field_schema.get("type") == "string"
            and field_schema.get("format") == "date"
        )

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if not isinstance(value, str):
            return False, [f"Expected a date string, got {type(value).__name__}."]
        if self._PATTERN.match(value.strip()):
            return True, []
        return False, [
            f"Value '{value}' is not a valid ISO 8601 date. "
            f"Expected format: YYYY-MM-DD (e.g. '2024-01-31'). "
            f"Ambiguous formats like MM/DD/YYYY or DD/MM/YYYY are not accepted."
        ]

    def transform(self, value: Any) -> Any:
        return value.strip()


class UnixTimestampValidator(TypeValidator):
    """
    Handles: {"type": "integer", "x-ferrata-validator": "unix_timestamp"}
    Validates Unix timestamp is in a sensible range.
    Reserved name: "unix_timestamp"
    """

    # Reasonable range: 1970-01-01 to 2100-01-01
    _MIN = 0
    _MAX = 4102444800

    def can_handle(self, field_schema: dict) -> bool:
        return (
            field_schema.get("type") == "integer"
            and field_schema.get("x-ferrata-validator") == "unix_timestamp"
        )

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if not isinstance(value, int):
            return False, [
                f"Expected a Unix timestamp (integer), got {type(value).__name__}."
            ]
        if value < self._MIN:
            return False, [f"Unix timestamp {value} is negative — timestamps cannot be before 1970."]
        if value > self._MAX:
            return False, [
                f"Unix timestamp {value} is far in the future (after 2100). "
                f"Check if this is a millisecond timestamp — divide by 1000 for seconds."
            ]
        return True, []

    def transform(self, value: Any) -> Any:
        return value


class USDateValidator(TypeValidator):
    """
    Handles: {"x-ferrata-validator": "us_date"}
    Accepts: MM/DD/YYYY
    Transforms: to ISO 8601 (YYYY-MM-DD)
    Reserved name: "us_date"
    """

    _PATTERN = re.compile(r"^(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{4})$")

    def can_handle(self, field_schema: dict) -> bool:
        return field_schema.get("x-ferrata-validator") == "us_date"

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if not isinstance(value, str):
            return False, [f"Expected a US date string (MM/DD/YYYY), got {type(value).__name__}."]
        if self._PATTERN.match(value.strip()):
            return True, []
        return False, [
            f"Value '{value}' is not a valid US date. "
            f"Expected format: MM/DD/YYYY (e.g. '01/31/2024')."
        ]

    def transform(self, value: Any) -> Any:
        m = self._PATTERN.match(value.strip())
        month, day, year = m.group(1), m.group(2), m.group(3)
        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"


class EUDateValidator(TypeValidator):
    """
    Handles: {"x-ferrata-validator": "eu_date"}
    Accepts: DD/MM/YYYY
    Transforms: to ISO 8601 (YYYY-MM-DD)
    Reserved name: "eu_date"
    """

    _PATTERN = re.compile(r"^(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/(\d{4})$")

    def can_handle(self, field_schema: dict) -> bool:
        return field_schema.get("x-ferrata-validator") == "eu_date"

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if not isinstance(value, str):
            return False, [f"Expected a EU date string (DD/MM/YYYY), got {type(value).__name__}."]
        if self._PATTERN.match(value.strip()):
            return True, []
        return False, [
            f"Value '{value}' is not a valid EU date. "
            f"Expected format: DD/MM/YYYY (e.g. '31/01/2024')."
        ]

    def transform(self, value: Any) -> Any:
        m = self._PATTERN.match(value.strip())
        day, month, year = m.group(1), m.group(2), m.group(3)
        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"


class BooleanCoercionValidator(TypeValidator):
    """
    Handles: {"type": "boolean"}
    Coerces: "true"/"false"/"1"/"0"/"yes"/"no" strings to bool.
    Rejects: anything else with a helpful message.
    Reserved name: "boolean"
    """

    _TRUE_STRINGS = {"true", "1", "yes", "on"}
    _FALSE_STRINGS = {"false", "0", "no", "off"}

    def can_handle(self, field_schema: dict) -> bool:
        return field_schema.get("type") == "boolean"

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if isinstance(value, bool):
            return True, []
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in self._TRUE_STRINGS or lowered in self._FALSE_STRINGS:
                return True, []
            return False, [
                f"Value '{value}' cannot be unambiguously coerced to boolean. "
                f"Expected: true, false, 1, 0, yes, or no."
            ]
        if isinstance(value, int) and value in (0, 1):
            return True, []
        return False, [
            f"Expected a boolean value, got {type(value).__name__} '{value}'. "
            f"Use true or false."
        ]

    def transform(self, value: Any) -> Any:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return bool(value)
        lowered = str(value).strip().lower()
        return lowered in self._TRUE_STRINGS


class NullRejectionValidator(TypeValidator):
    """
    Handles: any required field
    Rejects: None, empty string, whitespace-only strings.
    Not registered by name — applied automatically to required fields.
    Reserved name: "null_rejection"
    """

    def can_handle(self, field_schema: dict) -> bool:
        # Applied explicitly to required fields — not via can_handle auto-matching
        return False

    def validate(self, value: Any) -> tuple[bool, list[str]]:
        if value is None:
            return False, ["Field is required but received null."]
        if isinstance(value, str) and not value.strip():
            return False, ["Field is required but received an empty or whitespace-only string."]
        return True, []

    def transform(self, value: Any) -> Any:
        return value


# ─── Validator registry ───────────────────────────────────────────────────────

# Built-in reserved names — cannot be overridden by custom validators
BUILTIN_VALIDATORS: dict[str, TypeValidator] = {
    "iso8601_date":   ISO8601DateValidator(),
    "unix_timestamp": UnixTimestampValidator(),
    "us_date":        USDateValidator(),
    "eu_date":        EUDateValidator(),
    "boolean":        BooleanCoercionValidator(),
    "null_rejection": NullRejectionValidator(),
}

BUILTIN_RESERVED_NAMES = frozenset(BUILTIN_VALIDATORS.keys())


# ─── Validation result shapes ─────────────────────────────────────────────────

class ValidationRejected(Exception):
    """
    Raised internally when SchemaValidator decides to reject a call.
    Carries the structured error payload to return to the LLM.
    NOT propagated as a Python exception to the caller —
    caught immediately and converted to a structured ToolResult.
    """

    def __init__(
        self,
        error_code: ValidationErrorCode,
        tool_name: str,
        errors: list[str],
        received_arguments: dict,
    ) -> None:
        self.error_code = error_code
        self.tool_name = tool_name
        self.errors = errors
        self.received_arguments = received_arguments
        super().__init__(f"[{error_code.value}] {errors}")

    def to_dict(self) -> dict:
        """
        Return the structured error format the LLM receives.
        Format from spec Section 3.10.
        """
        return {
            "ferrata_validation_error": True,
            "tool_name": self.tool_name,
            "errors": self.errors,
            "received_arguments": self.received_arguments,
            "hint": "Please correct the above fields and retry the tool call.",
        }


# ─── SchemaValidator ──────────────────────────────────────────────────────────

class SchemaValidator:
    """
    Plugin 3: SchemaValidator

    Stateless — no external dependencies.
    Works identically in single-instance, multi-instance, and serverless.

    Usage:
        validator = SchemaValidator(
            coerce=True,
            strict_output=False,
            max_output_size_kb=50,
            max_input_size_kb=64,
            custom_validators=[("sap_date", SAPDateValidator())],
            input_sanitizer=my_sanitizer,
        )
    """

    def __init__(
        self,
        coerce: bool = True,
        strict_output: bool = False,
        max_output_size_kb: int | None = 50,
        max_input_size_kb: int | None = 64,
        custom_validators: list[tuple[str, TypeValidator]] | None = None,
        input_sanitizer: InputSanitizer | None = None,
    ) -> None:
        if max_output_size_kb is None:
            warnings.warn(
                "SchemaValidator: max_output_size_kb is None — no global output size limit. "
                "Per-tool limits still apply. Set a gateway default before deploying to production.",
                UserWarning,
                stacklevel=2,
            )
        if max_input_size_kb is None:
            warnings.warn(
                "SchemaValidator: max_input_size_kb is None — no global input size limit. "
                "Per-tool limits still apply. Set a gateway default before deploying to production.",
                UserWarning,
                stacklevel=2,
            )

        self._coerce = coerce
        self._strict_output = strict_output
        self._max_output_size_kb = max_output_size_kb
        self._max_input_size_kb = max_input_size_kb
        self._input_sanitizer = input_sanitizer

        # Build validator registry: name → validator
        # Builtin validators are always present and cannot be overridden
        self._validators: dict[str, TypeValidator] = dict(BUILTIN_VALIDATORS)
        self._auto_validators: list[tuple[str, TypeValidator]] = list(BUILTIN_VALIDATORS.items())

        for name, validator in (custom_validators or []):
            if name in BUILTIN_RESERVED_NAMES:
                raise ValueError(
                    f"Cannot register validator with reserved name '{name}'. "
                    f"Reserved names: {sorted(BUILTIN_RESERVED_NAMES)}"
                )
            self._validators[name] = validator
            self._auto_validators.append((name, validator))

    # ─── Public API ──────────────────────────────────────────────────────────

    async def before_call(self, ctx: CallContext) -> CallContext:
        """
        Validate and coerce inbound tool arguments.

        On validation failure: does NOT raise — sets ctx.validation_errors,
        appends REJECTED decision, and sets ctx.validation_result to the
        structured error dict. Caller (gateway) converts this to a ToolResult.

        On success: sets ctx.coerced_arguments, appends VALIDATED decision.
        """
        started_at = time.monotonic()

        # ── Step 1: Find tool schema ──────────────────────────────────────────
        tool = _find_tool(ctx.tool_call.name, ctx.selected_tools)
        if tool is None:
            latency_ms = (time.monotonic() - started_at) * 1000
            errors = [
                f"Tool '{ctx.tool_call.name}' was not found in the selected tool set. "
                f"This may indicate a prompt injection attempt or router misconfiguration."
            ]
            ctx.validation_errors = errors
            ctx.raw_arguments = copy.deepcopy(ctx.tool_call.args)
            ctx.coerced_arguments = ctx.raw_arguments
            ctx.validation_result = _make_error_dict(
                ctx.tool_call.name, errors, ctx.tool_call.args
            )
            ctx.append_decision(PluginDecision(
                plugin_name="SchemaValidator",
                action="REJECTED",
                detail=f"TOOL_NOT_IN_CONTEXT: '{ctx.tool_call.name}'",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            return ctx

        schema = tool.input_schema or {}
        properties = schema.get("properties", {})
        required_fields = set(schema.get("required", []))
        args = ctx.tool_call.args

        # ── Step 2: Check input payload size ─────────────────────────────────
        max_input_kb = (
            tool.max_input_size_kb
            if getattr(tool, "max_input_size_kb", None) is not None
            else self._max_input_size_kb
        )
        if max_input_kb is not None:
            serialised_size = len(json.dumps(args, ensure_ascii=False).encode("utf-8"))
            if serialised_size > max_input_kb * 1024:
                latency_ms = (time.monotonic() - started_at) * 1000
                errors = [
                    f"Input payload size {serialised_size / 1024:.1f}KB exceeds "
                    f"limit of {max_input_kb}KB for tool '{ctx.tool_call.name}'."
                ]
                ctx.raw_arguments = copy.deepcopy(args)
                ctx.coerced_arguments = ctx.raw_arguments
                ctx.validation_errors = errors
                ctx.validation_result = _make_error_dict(ctx.tool_call.name, errors, args)
                ctx.append_decision(PluginDecision(
                    plugin_name="SchemaValidator",
                    action="REJECTED",
                    detail=f"INPUT_TOO_LARGE: {serialised_size / 1024:.1f}KB > {max_input_kb}KB",
                    timestamp=datetime.utcnow(),
                    latency_ms=latency_ms,
                ))
                return ctx

        # ── Step 3: Store raw_arguments (deep copy — never reference original) 
        ctx.raw_arguments = copy.deepcopy(args)

        # ── Steps 4-5: Validate each field, check required ────────────────────
        _opts_coerce = getattr(ctx.options, "coerce", None)
        coerce = _opts_coerce if _opts_coerce is not None else self._coerce
        errors: list[str] = []
        coerced: dict[str, Any] = {}
        coercions: list[str] = []

        for field_name, field_schema in properties.items():
            value = args.get(field_name)

            # Required field null/empty check
            if field_name in required_fields:
                valid, errs = NullRejectionValidator().validate(value)
                if not valid:
                    errors.append(f"Field '{field_name}': {errs[0]}")
                    coerced[field_name] = value
                    continue

            if value is None and field_name not in required_fields:
                coerced[field_name] = value
                continue

            # Resolve TypeValidator for this field
            validator = self._resolve_validator(field_name, field_schema, tool.name)
            if validator is None:
                # Level 3: no validator — apply basic built-in coercion
                coerced_value, errs = _builtin_coerce(field_name, field_schema, value, coerce)
                if errs:
                    errors.extend(errs)
                    coerced[field_name] = value
                else:
                    coerced[field_name] = coerced_value
                continue

            # Run validator
            # transform() is only called when validate() returns True (spec Section 3.8).
            # coerce flag applies to Level 3 built-in type coercion only —
            # it does not override TypeValidator decisions.
            valid, errs = validator.validate(value)
            if valid:
                transformed = validator.transform(value)
                if transformed != value:
                    coercions.append(
                        f"{field_name} ({type(value).__name__}→{type(transformed).__name__})"
                    )
                coerced[field_name] = transformed
            else:
                errors.extend([f"Field '{field_name}': {e}" for e in errs])
                coerced[field_name] = value

        # Check for required fields missing entirely from args
        for field_name in required_fields:
            if field_name not in args and field_name not in properties:
                errors.append(
                    f"Field '{field_name}' is required but was not provided."
                )
            elif field_name not in args:
                errors.append(
                    f"Field '{field_name}' is required but was not provided."
                )
                coerced[field_name] = None

        # Copy through any extra fields not in schema
        for field_name, value in args.items():
            if field_name not in coerced:
                coerced[field_name] = value

        latency_ms = (time.monotonic() - started_at) * 1000

        # ── Step 6: Return structured error if validation failed ──────────────
        if errors:
            ctx.validation_errors = errors
            ctx.coerced_arguments = ctx.raw_arguments  # no partial coercion on failure
            ctx.validation_result = _make_error_dict(ctx.tool_call.name, errors, args)
            ctx.append_decision(PluginDecision(
                plugin_name="SchemaValidator",
                action="REJECTED",
                detail=f"{len(errors)} validation error(s): {'; '.join(errors[:2])}",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            return ctx

        # ── Step 7: Run InputSanitizer if configured ──────────────────────────
        if self._input_sanitizer is not None:
            try:
                san_result: SanitizationResult = await self._input_sanitizer.sanitize(
                    ctx.tool_call.name, coerced
                )
            except Exception as exc:
                logger.error(
                    "SchemaValidator: InputSanitizer raised unexpectedly for '%s': %s",
                    ctx.tool_call.name, exc,
                )
                san_result = SanitizationResult(allowed=False, reason=f"Sanitizer error: {exc}")

            if not san_result.allowed:
                san_errors = [
                    f"Input rejected by sanitizer: {san_result.reason or 'no reason given'}"
                ]
                ctx.validation_errors = san_errors
                ctx.coerced_arguments = ctx.raw_arguments
                ctx.validation_result = _make_error_dict(ctx.tool_call.name, san_errors, args)
                ctx.append_decision(PluginDecision(
                    plugin_name="SchemaValidator",
                    action="REJECTED",
                    detail=f"SANITIZATION_FAILED: {san_result.reason}",
                    timestamp=datetime.utcnow(),
                    latency_ms=latency_ms,
                ))
                return ctx

        # ── Step 8: All good — store coerced arguments ────────────────────────
        ctx.coerced_arguments = coerced
        ctx.validation_errors = []
        ctx.validation_result = None

        detail = "All fields valid."
        if coercions:
            detail = f"{len(coercions)} field(s) coerced: {', '.join(coercions)}."

        ctx.append_decision(PluginDecision(
            plugin_name="SchemaValidator",
            action="VALIDATED",
            detail=detail,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        return ctx

    def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """
        Validate and size-limit the tool's raw result.
        Never blocks the pipeline — tool has already executed.
        """
        started_at = time.monotonic()

        raw = result.raw_result

        # ── Step 1: Normalise to string ───────────────────────────────────────
        action = "OUTPUT_VALIDATED"
        if isinstance(raw, (dict, list)):
            try:
                serialised = json.dumps(raw, ensure_ascii=False, default=str)
            except Exception as exc:
                logger.warning("SchemaValidator: json.dumps failed for result: %s", exc)
                serialised = str(raw)
        elif isinstance(raw, str):
            serialised = raw
        elif raw is None:
            serialised = ""
        else:
            # Unexpected type — attempt str() as last resort
            logger.warning(
                "SchemaValidator: tool '%s' returned unexpected type %s — "
                "attempting str() conversion",
                ctx.tool_call.name, type(raw).__name__,
            )
            action = "OUTPUT_VALIDATED"  # non-fatal — still passes through
            serialised = str(raw)

        # ── Step 2: Check output size ─────────────────────────────────────────
        tool = _find_tool(ctx.tool_call.name, ctx.selected_tools)
        tool_max_kb = getattr(tool, "max_output_size_kb", None) if tool else None
        effective_max_kb = tool_max_kb if tool_max_kb is not None else self._max_output_size_kb

        was_truncated = False
        if effective_max_kb is not None:
            limit_bytes = effective_max_kb * 1024
            encoded = serialised.encode("utf-8")
            if len(encoded) > limit_bytes:
                original_len = len(encoded)
                truncated = encoded[:limit_bytes].decode("utf-8", errors="ignore")
                notice = (
                    f"\n[Result truncated at {effective_max_kb}KB. "
                    f"Full result contains {original_len} characters. "
                    f"Request a more specific query to retrieve complete data.]"
                )
                serialised = truncated + notice
                was_truncated = True
                action = "OUTPUT_TRUNCATED"

        # ── Step 3: Strict output validation (opt-in, never blocks) ──────────
        strict = getattr(ctx.options, "strict_output", self._strict_output)
        if strict and tool and tool.output_schema:
            # Log warning only — tool has already executed
            validation_ok = _validate_against_schema(raw, tool.output_schema)
            if not validation_ok:
                logger.warning(
                    "SchemaValidator: output for '%s' does not match declared output_schema "
                    "(strict_output=True). Result passed through — output validation "
                    "never blocks.",
                    ctx.tool_call.name,
                )

        latency_ms = (time.monotonic() - started_at) * 1000

        result.normalised_result = serialised
        result.was_truncated = was_truncated

        detail = f"Output: {len(serialised)} chars."
        if was_truncated:
            detail = (
                f"Result truncated from "
                f"{len(result.raw_result if isinstance(result.raw_result, str) else json.dumps(result.raw_result))}B "
                f"to {effective_max_kb}KB."
            )

        ctx.append_decision(PluginDecision(
            plugin_name="SchemaValidator",
            action=action,
            detail=detail,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        return result

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _resolve_validator(
        self,
        field_name: str,
        field_schema: dict,
        tool_name: str,
    ) -> TypeValidator | None:
        """
        Resolve a TypeValidator for a field.

        Resolution order (spec Section 3.6.1):
          Level 1: x-ferrata-validator explicit name
          Level 2: auto-match via can_handle()
          Level 3: None (caller falls back to built-in coercion)
        """
        # Level 1: explicit name
        explicit_name = field_schema.get("x-ferrata-validator")
        if explicit_name:
            validator = self._validators.get(explicit_name)
            if validator is None:
                raise ValueError(
                    f"Validator '{explicit_name}' referenced in tool '{tool_name}' "
                    f"field '{field_name}' is not registered. "
                    f"Register it at gateway startup via custom_validators."
                )
            return validator

        # Level 2: auto-match — exactly one must match or None
        matching = [
            (name, v) for name, v in self._auto_validators
            if v.can_handle(field_schema)
        ]

        if len(matching) == 0:
            return None

        if len(matching) == 1:
            return matching[0][1]

        # More than one matched — this should have been caught at startup
        # but raise clearly here too
        matched_names = [name for name, _ in matching]
        raise ValueError(
            f"Ambiguous validator match for field '{field_name}' in tool '{tool_name}': "
            f"multiple validators matched: {matched_names}. "
            f"Resolve by declaring x-ferrata-validator explicitly in the tool schema."
        )


# ─── Pure helper functions ────────────────────────────────────────────────────

def _find_tool(
    tool_name: str,
    selected_tools: list,
) -> ToolDefinition | None:
    """Find a ToolDefinition by name in the selected_tools list."""
    for ranked in selected_tools:
        if ranked.tool.name == tool_name:
            return ranked.tool
    return None


def _make_error_dict(
    tool_name: str,
    errors: list[str],
    received_arguments: dict,
) -> dict:
    """Build the structured validation error payload the LLM receives."""
    return {
        "ferrata_validation_error": True,
        "tool_name": tool_name,
        "errors": errors,
        "received_arguments": received_arguments,
        "hint": "Please correct the above fields and retry the tool call.",
    }


def _builtin_coerce(
    field_name: str,
    field_schema: dict,
    value: Any,
    coerce: bool,
) -> tuple[Any, list[str]]:
    """
    Level 3 coercion: apply Ferrata's built-in rules based on JSON Schema type only.
    Returns (coerced_value, errors). errors is empty on success.

    Coercion rules (from spec Section 3.5):
      string: strip whitespace
      number/integer: coerce numeric strings if coerce=True
      boolean: handled by BooleanCoercionValidator (Level 2) — shouldn't reach here
    """
    schema_type = field_schema.get("type")

    if schema_type == "string":
        if isinstance(value, str):
            return value.strip(), []
        if coerce:
            return str(value), []
        return value, [
            f"Field '{field_name}': expected string, got {type(value).__name__}."
        ]

    if schema_type in ("number", "integer"):
        if isinstance(value, (int, float)):
            return value, []
        if isinstance(value, str) and coerce:
            try:
                if schema_type == "integer":
                    return int(value.strip()), []
                return float(value.strip()), []
            except ValueError:
                pass
        return value, [
            f"Field '{field_name}': expected {schema_type}, "
            f"got {type(value).__name__} '{value}'."
        ]

    if schema_type == "array":
        if isinstance(value, list):
            return value, []
        return value, [
            f"Field '{field_name}': expected array (list), got {type(value).__name__}."
        ]

    if schema_type == "object":
        if isinstance(value, dict):
            return value, []
        return value, [
            f"Field '{field_name}': expected object (dict), got {type(value).__name__}."
        ]

    # No type declared — pass through
    return value, []


def _validate_against_schema(value: Any, schema: dict) -> bool:
    """
    Basic structural output schema check.
    Only checks top-level type — not a full JSON Schema validator.
    Used for strict_output=True warnings only (never blocks).
    """
    schema_type = schema.get("type")
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type in ("number", "integer"):
        return isinstance(value, (int, float))
    if schema_type == "boolean":
        return isinstance(value, bool)
    return True  # no type declared — assume OK
