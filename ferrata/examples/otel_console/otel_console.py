"""
examples/otel_console.py

Ferrata — OTel Console Output Demo

Shows exactly what Ferrata emits to OpenTelemetry for a single tool call:
  - Audit log record (AuditLogger)
  - Metrics (UsageTracker)

Everything prints to stdout via ConsoleExporter — no collector, no infrastructure.
This is the fastest way to see what your OTel backend will receive in production.

Requirements:
    pip install opentelemetry-sdk opentelemetry-api

Run from the project root:
    python3 examples/otel_console.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── OpenTelemetry setup ───────────────────────────────────────────────────────

from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import ConsoleLogExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
from opentelemetry._logs import set_logger_provider
from opentelemetry.metrics import set_meter_provider

# Logger — prints each audit record as a structured JSON log to stdout
logger_provider = LoggerProvider()
logger_provider.add_log_record_processor(
    SimpleLogRecordProcessor(ConsoleLogExporter())
)
set_logger_provider(logger_provider)
otel_logger = logger_provider.get_logger("ferrata.audit")

# Meter — collects metrics and flushes to console at the end
metric_reader = PeriodicExportingMetricReader(
    ConsoleMetricExporter(),
    export_interval_millis=60_000,   # we flush manually at the end
)
meter_provider = MeterProvider(metric_readers=[metric_reader])
set_meter_provider(meter_provider)
otel_meter = meter_provider.get_meter("ferrata.usage")

# ── Ferrata imports ───────────────────────────────────────────────────────────

from ferrata.core.enums import AlertLevel
from ferrata.core.models import (
    BudgetStatus,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.gateway import ToolGateway
from ferrata.plugins.defaults import (
    InMemoryTenantToolRepository,
    NoRedactionPolicy,
    NoWAL,
)
from ferrata.plugins.interfaces import BudgetProvider, EmbeddingBackend


# ── Minimal fake embedder ─────────────────────────────────────────────────────

class SimpleEmbedder(EmbeddingBackend):
    async def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]
    @property
    def model_id(self) -> str:
        return "demo-embedder-v1"


# ── A tool that returns real data ─────────────────────────────────────────────

async def get_contract(contract_id: str) -> dict:
    return {
        "contract_id": contract_id,
        "status": "active",
        "counterparty": "Apex Capital Ltd",
        "value_usd": 4_500_000,
    }


# ── Gateway setup ─────────────────────────────────────────────────────────────

async def build_gateway() -> ToolGateway:
    tool = ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name="get_contract",
        version=1,
        checksum=ToolDefinition.compute_checksum("get_contract", "Get a contract by ID", ()),
        description="Get a contract by ID",
        tags=(),
        input_schema={
            "properties": {"contract_id": {"type": "string"}},
            "required": ["contract_id"],
        },
        output_schema=None,
        owner="demo",
        tenant_ids=("tenant_a",),
    )

    repo = InMemoryTenantToolRepository()
    repo.register_tool(tool, tenant_ids=["tenant_a"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateway = ToolGateway(
            repository=repo,
            embedding_backend=SimpleEmbedder(),
            # Wire in the OTel logger and meter
            otel_logger=otel_logger,
            otel_meter=otel_meter,
        )

    gateway._semantic_router.store_embedding(tool.tool_id, [1.0, 0.0, 0.0])
    return gateway


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    print("\n" + "═" * 65)
    print("  Ferrata — OTel Console Output Demo")
    print("═" * 65)
    print("""
  This demo executes one tool call and shows the OTel signals
  Ferrata emits. In production these go to your OTel collector.
  Here they print to stdout.

  Signals emitted:
    → AuditLogger  : one structured log record per tool call
    → UsageTracker : counters and histograms (flushed at end)
""")

    gateway = await build_gateway()
    await gateway.startup()

    print("─" * 65)
    print("  Executing: get_contract(contract_id='CT-1234')")
    print("─" * 65)
    print()

    result = await gateway.execute(
        tenant_id="tenant_a",
        tool_call=ToolCall(
            name="get_contract",
            args={"contract_id": "CT-1234"},
            id=str(uuid.uuid4()),
        ),
        message="get contract CT-1234",
        tool_fn=get_contract,
        user_id="alice",
    )

    print()
    print("─" * 65)
    print(f"  Result: {result.final_result.status.value}")
    print(f"  Output: {result.normalised_result[:80]}...")
    print("─" * 65)

    # Flush metrics — forces ConsoleMetricExporter to print everything collected
    print("\n  Flushing metrics...\n")
    metric_reader.force_flush()

    print("\n" + "═" * 65)
    print("  Done.")
    print("═" * 65 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
