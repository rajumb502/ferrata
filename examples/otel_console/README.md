# OTel Console Demo

Shows exactly what Ferrata emits to OpenTelemetry for a single tool call,
printed directly to stdout. No collector, no infrastructure — just install
the OTel SDK and run.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install opentelemetry-sdk opentelemetry-api
```

## Run

```bash
python3 examples/otel_console.py
```

## What you'll see

**One audit log record** printed by `AuditLogger` after the tool call completes.
This is what your OTel backend (Datadog, Grafana, Splunk, etc.) receives in
production. It contains the full audit trail for the call: tenant, user,
function name, arguments, outcome, retry count, tamper-evident hash, and the
complete plugin decision log.

Example:

```
{
    "body": "{\"request_id\": \"...\", \"tenant_id\": \"tenant_a\", \"function_name\": \"get_contract\",
              \"outcome\": \"SUCCESS\", \"retry_count\": 0, \"escalated\": false,
              \"record_hash\": \"a3f9...\", \"schema_version\": 1}",
    "severity_text": "INFO",
    "attributes": {
        "ferrata.record_type": "audit",
        "ferrata.tenant_id": "tenant_a",
        "ferrata.function_name": "get_contract",
        "ferrata.outcome": "SUCCESS"
    }
}
```

**Metric data points** flushed by `UsageTracker` at the end. These are the
counters and histograms Ferrata records for every tool call — call totals,
latency, input/output sizes, router selection ratios. In production these
feed your dashboards and alerts.

## What this demonstrates

- `AuditLogger` with a real OTel logger — not a no-op
- `UsageTracker` with a real OTel meter — actual metric instruments
- `record_hash` in the audit record — the tamper-evident SHA-256 field
- The OTel signal structure your backend will receive

## The difference from the test suite

The test suite (`tests/test_usage_audit.py`) verifies correctness — it asserts
on field values, record hashes, and WAL behaviour using `NoWAL` and in-memory
components. It does not need OTel installed.

This example is for visibility — it shows the actual wire format of what
Ferrata emits. Both are useful; they answer different questions.
