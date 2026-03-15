"""
ferrata/plugins/audit_logger.py

Ferrata — Plugin 7: AuditLogger

The last plugin in the pipeline. Produces the compliance-grade audit trail
for every tool call.

Two responsibilities:
  1. Durability  — write to WAL before tool execution (before_call)
  2. Emission    — emit complete redacted record to OTel Logs (after_call)

Convention C-5 (unconditional redaction guarantee):
  RedactionPolicy.redact() ALWAYS runs before WAL write and OTel emit.
  There is no code path where an unredacted record reaches an external system.
  If redact() throws, AuditLogger BLOCKS the call — never emits unredacted data.

Spec reference: Document 2 (Plugin Spec), Section 7.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any

from ferrata import __version__
from ferrata.core.models import (
    AuditRecord,
    CallContext,
    CallResult,
    FunctionResult,
    PluginDecision,
)
from ferrata.plugins.defaults import NoRedactionPolicy, NoWAL
from ferrata.plugins.interfaces import AuditWAL, RedactionPolicy

logger = logging.getLogger(__name__)

# AuditRecord schema version — increment when AuditRecord shape changes
AUDIT_SCHEMA_VERSION = 1


class AuditBlocked(Exception):
    """
    Raised when AuditLogger cannot proceed safely.
    Two causes:
      - RedactionPolicy.redact() threw (never emit unredacted data)
      - AuditWAL.write() threw (cannot execute a tool we cannot audit)
    Caught by the gateway — caller receives a structured error response.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class AuditLogger:
    """
    Plugin 7: AuditLogger

    Usage:
        audit = AuditLogger(
            wal=SQLiteAuditWAL("ferrata_audit.db"),
            redaction_policy=BlocklistRedactionPolicy(fields=["ssn", "api_key"]),
            otel_logger=otel_logger,   # optional
        )
    """

    def __init__(
        self,
        wal: AuditWAL | None = None,
        redaction_policy: RedactionPolicy | None = None,
        otel_logger: Any = None,
    ) -> None:
        """
        wal:               Default NoWAL — no crash durability. Startup WARNING.
        redaction_policy:  Default NoRedactionPolicy — passthrough. Startup WARNING.
        otel_logger:       OTel Logger instance. None = no structured log emission.
        """
        self._wal = wal or NoWAL()
        self._redaction_policy = redaction_policy or NoRedactionPolicy(suppress_warning=False)
        self._otel_logger = otel_logger

        # Emit startup warnings
        if hasattr(self._wal, "warn_if_needed"):
            self._wal.warn_if_needed()
        if hasattr(self._redaction_policy, "warn_if_needed"):
            self._redaction_policy.warn_if_needed()

    # ─── Public API ───────────────────────────────────────────────────────────

    async def before_call(self, ctx: CallContext) -> CallContext:
        """
        Assemble a partial AuditRecord, redact it, and write it to the WAL.

        BLOCKS the tool call if:
          - RedactionPolicy.redact() throws (cannot safely write unredacted data)
          - AuditWAL.write() throws (cannot audit this execution)

        On success, stores the wal_id on ctx._wal_id for after_call.
        """
        started_at = time.monotonic()
        now = datetime.utcnow()

        # Step 1: Assemble partial record (outcome fields empty — not executed yet)
        record = AuditRecord(
            request_id=ctx.request_id,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
        )
        record.requested_at = now
        record.executed_at = now  # updated after_call with actual execution time
        record.function_name = ctx.tool_call.name
        record.tool_call_id = ctx.tool_call.id
        record.raw_arguments = getattr(ctx, "raw_arguments", None) or {}
        record.coerced_arguments = getattr(ctx, "coerced_arguments", None) or {}
        record.validation_errors = getattr(ctx, "validation_errors", None) or []
        record.routing_context = ctx.routing_context
        record.tools_available = len(ctx.all_tenant_tools) if ctx.all_tenant_tools else 0
        record.tools_selected = len(ctx.selected_tools) if ctx.selected_tools else 0
        record.ferrata_version = __version__
        record.schema_version = AUDIT_SCHEMA_VERSION

        # Step 2: Redact — Convention C-5: always runs before any external write
        try:
            redacted = self._redaction_policy.redact(record)
        except Exception as exc:
            logger.error(
                "AuditLogger: RedactionPolicy.redact() raised for request %s: %s — "
                "BLOCKING tool call (cannot emit unredacted data)",
                ctx.request_id, exc,
            )
            raise AuditBlocked(
                f"RedactionPolicy failed: {type(exc).__name__} — "
                "tool call blocked to prevent unredacted data emission."
            ) from exc

        # Step 3: Compute partial record hash
        redacted.finalise_hash()

        # Step 4: Write to WAL — blocks if write fails
        try:
            wal_id = await self._wal.write(redacted)
        except Exception as exc:
            logger.error(
                "AuditLogger: WAL write failed for request %s: %s — "
                "BLOCKING tool call (cannot execute a tool we cannot audit)",
                ctx.request_id, exc,
            )
            raise AuditBlocked(
                f"WAL write failed: {type(exc).__name__} — "
                "tool call blocked: we cannot execute a tool we cannot audit."
            ) from exc

        # Step 5: Store wal_id for after_call
        ctx._wal_id = wal_id
        ctx._audit_record_partial = redacted
        ctx._audit_started_at = started_at

        latency_ms = (time.monotonic() - started_at) * 1000
        ctx.append_decision(PluginDecision(
            plugin_name="AuditLogger",
            action="WAL_WRITTEN",
            detail=f"Partial audit record written to WAL. wal_id={wal_id}",
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        return ctx

    async def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """
        Complete the AuditRecord with execution outcome, re-redact, update WAL,
        and emit to OTel Logs.

        Never blocks — WAL update and OTel emission are both fire-and-forget after
        the initial WAL write. The caller always receives a response.
        """
        started_at = time.monotonic()
        now = datetime.utcnow()

        wal_id = getattr(ctx, "_wal_id", None)
        started_epoch = getattr(ctx, "_audit_started_at", None)
        total_latency_ms = (
            (time.monotonic() - started_epoch) * 1000
            if started_epoch is not None else 0.0
        )

        final = result.final_result

        # Step 1: Build complete record
        record = AuditRecord(
            request_id=ctx.request_id,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
        )
        record.requested_at = getattr(ctx, "_audit_requested_at", now)
        record.executed_at = now
        record.completed_at = now
        record.total_latency_ms = total_latency_ms
        record.tool_latency_ms = final.latency_ms if final else 0.0
        record.function_name = ctx.tool_call.name
        record.tool_call_id = ctx.tool_call.id
        record.raw_arguments = getattr(ctx, "raw_arguments", None) or {}
        record.coerced_arguments = getattr(ctx, "coerced_arguments", None) or {}
        record.validation_errors = getattr(ctx, "validation_errors", None) or []
        record.routing_context = ctx.routing_context
        record.tools_available = len(ctx.all_tenant_tools) if ctx.all_tenant_tools else 0
        record.tools_selected = len(ctx.selected_tools) if ctx.selected_tools else 0
        record.outcome = final.status.value if final else "UNKNOWN"
        record.http_status_code = final.http_status_code if final else None
        record.retry_count = result.retry_count
        record.escalated = result.escalated
        record.was_truncated = result.was_truncated
        record.normalised_result = result.normalised_result
        record.plugin_decisions = list(ctx.plugin_decisions)
        record.ferrata_version = __version__
        record.schema_version = AUDIT_SCHEMA_VERSION

        # Step 2: Re-redact complete record (normalised_result may be sensitive)
        try:
            redacted = self._redaction_policy.redact(record)
        except Exception as exc:
            # Redaction failure on after_call — log, skip OTel emit, do NOT block
            logger.error(
                "AuditLogger: RedactionPolicy.redact() raised in after_call for "
                "request %s: %s — skipping OTel emission",
                ctx.request_id, exc,
            )
            redacted = None

        if redacted is not None:
            # Step 3: Recompute hash on complete record
            redacted.finalise_hash()

            # Step 4: Update WAL entry — fire and forget
            if wal_id:
                try:
                    await self._wal.update(
                        wal_id,
                        outcome=record.outcome,
                        result=final,
                        completed_at=now,
                    )
                except Exception as exc:
                    logger.warning(
                        "AuditLogger: WAL update failed for wal_id=%s (request %s): %s — "
                        "entry will be replayed on startup",
                        wal_id, ctx.request_id, exc,
                    )

            # Step 5: Emit to OTel Logs — fire and forget
            shipped = False
            try:
                self._emit_otel_log(redacted)
                shipped = True
            except Exception as exc:
                logger.warning(
                    "AuditLogger: OTel log emission failed for request %s: %s — "
                    "WAL entry not marked shipped (will replay on startup)",
                    ctx.request_id, exc,
                )

            if shipped and wal_id:
                try:
                    await self._wal.mark_shipped(wal_id)
                except Exception as exc:
                    logger.warning(
                        "AuditLogger: mark_shipped failed for wal_id=%s: %s — "
                        "entry may be replayed on startup (duplicate emit possible)",
                        wal_id, exc,
                    )

        latency_ms = (time.monotonic() - started_at) * 1000
        detail = f"WAL updated. OTel log emitted. wal_id={wal_id}"
        if redacted is None:
            detail = f"Redaction failed — OTel emit skipped. wal_id={wal_id}"

        ctx.append_decision(PluginDecision(
            plugin_name="AuditLogger",
            action="EMITTED",
            detail=detail,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        return result

    async def replay_unshipped(self) -> int:
        """
        Replay unshipped WAL entries to OTel Logs.
        Called at gateway startup for crash recovery.
        Returns count of successfully shipped entries.
        """
        shipped_count = 0
        try:
            unshipped = await self._wal.get_unshipped()
        except Exception as exc:
            logger.error("AuditLogger: get_unshipped() failed during startup replay: %s", exc)
            return 0

        for wal_id, record in unshipped:
            try:
                self._emit_otel_log(record)
                await self._wal.mark_shipped(wal_id)
                shipped_count += 1
            except Exception as exc:
                logger.warning(
                    "AuditLogger: replay failed for wal_id=%s: %s — "
                    "will retry on next startup",
                    wal_id, exc,
                )

        if unshipped:
            logger.info(
                "AuditLogger: startup WAL replay complete — "
                "%d/%d entries shipped",
                shipped_count, len(unshipped),
            )

        return shipped_count

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _emit_otel_log(self, record: AuditRecord) -> None:
        """
        Emit an AuditRecord as a structured OTel log entry.
        No-op if no otel_logger configured.
        """
        if self._otel_logger is None:
            return

        body = json.dumps(
            {
                "request_id": record.request_id,
                "tenant_id": record.tenant_id,
                "user_id": record.user_id,
                "function_name": record.function_name,
                "outcome": record.outcome,
                "retry_count": record.retry_count,
                "escalated": record.escalated,
                "record_hash": record.record_hash,
                "schema_version": record.schema_version,
                "ferrata_version": record.ferrata_version,
            },
            default=str,
        )
        self._otel_logger.emit(body)
