# Ferrata — Document 3: Infrastructure & Integration

**Version 1.0 · March 2026**

Documents 1 and 2 specify what Ferrata does. This document specifies how to run it.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Gateway wiring](#2-gateway-wiring)
3. [Deployment profiles](#3-deployment-profiles)
4. [Backend reference](#4-backend-reference)
5. [Startup and health](#5-startup-and-health)
6. [LangChain and LangGraph integration](#6-langchain-and-langgraph-integration)
7. [From demo to production](#7-from-demo-to-production)
8. [Plugin statefulness reference](#8-plugin-statefulness-reference)

---

## 1. Repository layout

```
ferrata/
  ferrata/
    __init__.py              # version
    gateway.py               # ToolGateway — the public entry point
    core/
      __init__.py            # exports all public shapes
      enums.py               # all status and error enums
      exceptions.py          # Ferrata-specific exception classes
      models.py              # all 20 dataclasses (Document 1)
    plugins/
      __init__.py
      interfaces.py          # 16 abstract base classes
      defaults.py            # reference implementations
      tenant_isolation.py    # Plugin 1
      semantic_router.py     # Plugin 2
      schema_validator.py    # Plugin 3
      execution_sandbox.py   # Plugin 4
      retry_manager.py       # Plugin 5
      usage_tracker.py       # Plugin 6
      audit_logger.py        # Plugin 7
  tests/
    test_core_models.py      # 93 tests
    test_tenant_isolation.py # 47 tests
    test_semantic_router.py  # 47 tests
    test_schema_validator.py # 107 tests
    test_execution_sandbox.py # 54 tests
    test_retry_manager.py    # 58 tests
    test_usage_audit.py      # 41 tests
    test_gateway.py          # 33 tests
  examples/
    fincorp_demo.py          # 3-tenant reference implementation
    README.md
```

All tests are plain Python — no test framework required:

```bash
python3 tests/test_gateway.py
```

---

## 2. Gateway wiring

`ToolGateway` is the single public entry point. It accepts all plugin configuration
at construction time and assembles the pipeline internally. Callers interact with
two methods: `get_tools()` and `execute()`.

### Minimal setup

Zero external dependencies. Everything runs in-process.

```python
from ferrata.gateway import ToolGateway
from ferrata.plugins.defaults import InMemoryTenantToolRepository

repo = InMemoryTenantToolRepository()
repo.register_tool(my_tool, tenant_ids=["my_tenant"])

gateway = ToolGateway(
    repository=repo,
    embedding_backend=LocalEmbedder(),  # sentence-transformers, no API calls
)
await gateway.startup()
```

### Full configuration

Every parameter has a sensible default. Override only what you need.

```python
gateway = ToolGateway(
    # Required
    repository=PostgresTenantToolRepository(dsn="..."),
    embedding_backend=OpenAIEmbedder(model="text-embedding-3-small"),

    # Auth and permissions
    authenticator=JWTAuthenticator(secret="..."),
    permission_checker=StaticRBACChecker(role_map={...}),

    # Governance
    execution_policy=RateLimitPolicy(limit=100, window_seconds=60, counter=RedisCounter()),
    budget_provider=MyBudgetProvider(),
    input_sanitizer=SQLInjectionSanitizer(),
    redaction_policy=BlocklistRedactionPolicy(fields=["ssn", "api_key"]),

    # Audit
    wal=SQLiteAuditWAL(path="./ferrata_audit.wal"),

    # Retry
    retry_policy=StandardRetryPolicy(
        on_http_5xx=RetryConfig(max_attempts=3, base_delay=2.0, backoff_factor=2.0),
        on_http_429=RetryConfig(max_attempts=3, respect_retry_after=True),
    ),
    escalation_handler=WebhookEscalation(url="https://alerts.example.com/ferrata"),

    # Routing
    max_tools=15,
    min_similarity=0.0,
    always_include_top=3,
    top_p=None,

    # Sizing
    default_timeout=30.0,
    max_output_size_kb=50,
    max_input_size_kb=64,

    # Custom validators registered by name
    custom_validators=[
        ("contract_id", ContractIDValidator()),
        ("iban", IBANValidator()),
    ],

    # OTel (configured once, shared by UsageTracker and AuditLogger)
    otel_tracer=tracer,
    otel_meter=meter,
    otel_logger=logger,
)
await gateway.startup()
```

### get_tools()

Call this before asking the LLM to select a tool. Pass the result as the `tools`
parameter in your LLM API call.

```python
tools = await gateway.get_tools(
    tenant_id="biz_unit_a",
    message="get the contract for Apex Capital",
    user_id="alice",           # optional
    request_id="req-abc123",   # optional — links get_tools trace to execute trace
    headers=request.headers,   # optional — passed to RequestAuthenticator
)

# tools is a list[ToolDefinition]
# Convert to your LLM's tool format:
openai_tools = [tool.to_openai_format() for tool in tools]
```

### execute()

Call this when the LLM returns a tool call.

```python
result = await gateway.execute(
    tenant_id="biz_unit_a",
    tool_call=ToolCall(
        name=llm_tool_call["name"],
        args=llm_tool_call["args"],
        id=llm_tool_call["id"],
    ),
    message="get the contract for Apex Capital",
    tool_fn=get_contract,       # your async Python function
    user_id="alice",
    request_id="req-abc123",
    options=RequestOptions(
        max_tools=5,            # per-request SemanticRouter override
        timeout=60.0,           # per-request timeout override
        coerce=False,           # strict validation mode
    ),
)

if result.succeeded:
    # Feed result.normalised_result back to the LLM as tool output
    pass
elif result.pending_retry:
    # VALIDATION_ERROR — feed result.final_result.error_message to LLM
    # LLM will self-correct and call execute() again with corrected args
    # Pass attempt_number=result.next_attempt_number on the next call
    pass
else:
    # Permanent failure — result.final_result.status explains why
    pass
```

### LangChain tool call conversion

```python
from langchain_core.messages import AIMessage

ai_message: AIMessage = llm.invoke(messages)

for lc_tool_call in ai_message.tool_calls:
    result = await gateway.execute(
        tenant_id=tenant_id,
        tool_call=ToolCall(
            name=lc_tool_call["name"],
            args=lc_tool_call["args"],
            id=lc_tool_call["id"],
        ),
        message=user_message,
        tool_fn=TOOL_REGISTRY[lc_tool_call["name"]],
    )
```

LangChain's `tool_calls` format is Ferrata's canonical `ToolCall` format. No conversion
needed — field names are identical.

---

## 3. Deployment profiles

Four profiles cover the most common cases. Every component that differs from the
previous profile is marked.

### Profile 1: Local development

No external infrastructure. Everything in-process.

```python
gateway = ToolGateway(
    repository=InMemoryTenantToolRepository(),
    embedding_backend=LocalEmbedder(model="all-MiniLM-L6-v2"),
    # All other plugins use defaults:
    # NoAuthenticator, AllowAllChecker, NoOpPolicy
    # ModelCorrectionOnlyPolicy, LogAndFailEscalation
    # NoBudgetProvider, NoRedactionPolicy (with startup warning)
    # NoWAL (with startup warning)
    default_timeout=30.0,
)
await gateway.startup()
```

Startup warnings for `NoWAL` and `NoRedactionPolicy` are expected and intentional.
They remind you to configure proper backends before production.

### Profile 2: Single-instance server

Persistent process — ECS task, EC2, VM, bare metal. SQLite for all storage.
Embeddings warm in memory after first load.

```python
gateway = ToolGateway(
    repository=SQLiteTenantToolRepository(path="./ferrata.db"),
    embedding_backend=OpenAIEmbedder(model="text-embedding-3-small"),
    embedding_cache=InMemoryEmbeddingCache(),   # process-local, fast
    wal=SQLiteAuditWAL(path="./ferrata_audit.wal"),
    redaction_policy=BlocklistRedactionPolicy(fields=["ssn", "api_key", "password"]),
    otel_tracer=tracer,
    otel_meter=meter,
    default_timeout=30.0,
)
await gateway.startup()
```

**When this profile stops working:** When you need more than one instance — for
redundancy, capacity, or zero-downtime deploys. At that point, in-process state
(embedding cache, tool list cache) diverges across instances. Move to Profile 3.

### Profile 3: Multi-instance server

Multiple instances behind a load balancer — Kubernetes, ECS service, multiple VMs.
All stateful backends move to shared external services.

```python
gateway = ToolGateway(
    repository=PostgresTenantToolRepository(dsn=os.environ["DB_DSN"]),
    embedding_backend=OpenAIEmbedder(model="text-embedding-3-small"),
    embedding_cache=RedisEmbeddingCache(url=os.environ["REDIS_URL"]),
    execution_policy=RateLimitPolicy(
        limit=100,
        window_seconds=60,
        counter=RedisCounter(url=os.environ["REDIS_URL"]),
        key_strategy="tenant",
    ),
    wal=PostgresAuditWAL(dsn=os.environ["DB_DSN"]),
    redaction_policy=BlocklistRedactionPolicy(fields=["ssn", "api_key", "password"]),
    otel_tracer=tracer,
    otel_meter=meter,
    cache_ttl_seconds=300,
    default_timeout=30.0,
)
await gateway.startup()
```

**Key difference from Profile 2:** `RedisEmbeddingCache` and `RedisCounter` ensure
all instances see the same state. `PostgresAuditWAL` means WAL entries survive any
single instance crashing. Tenant tool list cache TTL matters — 300s means tool
permission changes take up to 5 minutes to propagate. Reduce for faster propagation,
increase to reduce DB load.

### Profile 4: Serverless

AWS Lambda, GCP Cloud Run, Azure Functions. Local filesystem is ephemeral. No
persistent TCP connections. Cold start latency matters.

```python
gateway = ToolGateway(
    repository=DynamoDBTenantToolRepository(table=os.environ["DYNAMO_TABLE"]),
    embedding_backend=OpenAIEmbedder(model="text-embedding-3-small"),
    embedding_cache=UpstashEmbeddingCache(url=os.environ["UPSTASH_URL"]),
    snapshot_backend=S3SnapshotBackend(bucket=os.environ["SNAPSHOT_BUCKET"]),
    execution_policy=RateLimitPolicy(
        limit=100,
        window_seconds=60,
        counter=UpstashCounter(url=os.environ["UPSTASH_URL"]),
    ),
    wal=DynamoDBWAL(table=os.environ["AUDIT_TABLE"]),
    redaction_policy=BlocklistRedactionPolicy(fields=["ssn", "api_key", "password"]),
    otel_tracer=tracer,
    otel_meter=meter,
    default_timeout=25.0,   # leave 5s headroom before Lambda's 30s limit
)
await gateway.startup()
```

**Serverless-specific notes:**

`gateway.startup()` runs in the Lambda init phase — before any handler invocation.
This is where WAL replay happens. Handler invocations only see `is_ready=True`.

`SnapshotBackend` is the most important serverless optimisation. On cold start,
`SemanticRouter` downloads a pre-built embedding snapshot from S3 rather than
fetching all tool embeddings from DynamoDB. For 14 tools this saves ~200ms. For
100+ tools it saves seconds.

`UpstashEmbeddingCache` and `UpstashCounter` use HTTP rather than persistent TCP.
Standard Redis clients open persistent connections — fine for long-lived servers,
fatal for Lambda where each invocation may land on a different execution environment.

`default_timeout=25.0` — Lambda has a hard timeout (typically 30s). Set Ferrata's
timeout 5 seconds lower to ensure the function can complete gracefully and write
its audit record before Lambda kills the process.

---

## 4. Backend reference

> Prefer backends you already operate over introducing new infrastructure solely
> for Ferrata.

### Tool repository

| Backend | Profile | Notes |
|---|---|---|
| `InMemoryTenantToolRepository` | Dev/test only | Lost on restart. Tools registered in code. |
| `SQLiteTenantToolRepository` | Single instance | Default. Zero infrastructure. Auto-created. |
| `PostgresTenantToolRepository` | Multi-instance | Shared across instances. |
| `FileTenantToolRepository` | GitOps workflows | Reads YAML/JSON. File-watches for live reload. |
| `DynamoDBTenantToolRepository` | AWS serverless | No persistent connections. |
| `FirestoreTenantToolRepository` | GCP serverless | Native GCP serverless option. |

### Embedding cache

| Backend | Profile | Notes |
|---|---|---|
| `InMemoryEmbeddingCache` | Dev / single instance | Process-local. Lost on restart — acceptable (cache is lossy). |
| `RedisEmbeddingCache` | Multi-instance server | Shared across instances. Standard choice. |
| `UpstashEmbeddingCache` | Serverless | HTTP-based. No persistent TCP. |
| `LocalFileEmbeddingCache` | Single instance | Persists across restarts. Not shared. |

### Snapshot backend (serverless cold start)

Only needed for serverless deployments. Eliminates per-cold-start DB round trips by
pre-fetching all tool embeddings from object storage.

| Backend | Cloud |
|---|---|
| `S3SnapshotBackend` | AWS |
| `GCSSnapshotBackend` | GCP |
| `AzureBlobSnapshotBackend` | Azure |
| `MinIOSnapshotBackend` | Self-hosted |
| `CloudflareR2SnapshotBackend` | Cloudflare |
| `LocalFileSnapshotBackend` | Dev / single instance |

Generate snapshots before deployment with the CLI:

```bash
ferrata embed --config ferrata_tools.yaml --snapshot
```

### AtomicCounter (rate limiting)

Required for `RateLimitPolicy`. Must be atomic — `increment` and check must happen
as a single indivisible operation to prevent race conditions in multi-instance
deployments.

| Backend | Profile | Notes |
|---|---|---|
| `InMemoryCounter` | Single-process dev/test ONLY | Not safe across instances. |
| `RedisCounter` | Multi-instance server | Fast, atomic `INCR` with TTL. |
| `UpstashCounter` | Serverless | HTTP-based Redis. No persistent TCP. |
| `DynamoDBCounter` | AWS serverless | Atomic `UpdateItem`. |
| `DBBackedCounter` | Low traffic | Same DB as repository. Slower but zero extra infra. |

### Audit WAL

| Backend | Profile | Notes |
|---|---|---|
| `NoWAL` | Dev only | No persistence. Startup WARNING. |
| `SQLiteAuditWAL` | Single instance | Default for persistent server. Zero infrastructure. |
| `FileAuditWAL` | Single instance | Append-only. Simplest possible option. |
| `PostgresAuditWAL` | Multi-instance or serverless | Shared, durable. |
| `DynamoDBWAL` | AWS serverless | Serverless-friendly. |

### Vector store (100+ tools)

Only needed when a tenant has more than 100 tools. Below that threshold,
`SemanticRouter` loads all embeddings in-process and computes similarity directly —
no vector store required.

| Backend | Notes |
|---|---|
| `PgvectorBackend` | Postgres extension. No separate infrastructure. |
| `QdrantBackend` | Open source, self-hosted. |
| `PineconeBackend` | Managed, serverless. |
| `ChromaBackend` | Good for local development and testing. |

### OTel exporter

Ferrata emits standard OTel signals. Configure the exporter once via the OTel SDK —
any OTel-compatible backend works without custom Ferrata integration.

| Exporter | Use for |
|---|---|
| `ConsoleSpanExporter` | Development — prints to stdout |
| `InMemorySpanExporter` | Tests — assert on emitted spans |
| `OTLPSpanExporter` | Production — sends to OTel collector |

Observability backends: Grafana, Datadog, Honeycomb, AWS CloudWatch, Google Cloud
Operations, Azure Monitor, Splunk, Elastic — any that accept OTel signals.

---

## 5. Startup and health

### Startup sequence

```python
await gateway.startup()
```

1. Checks the WAL for unshipped entries from previous runs
2. Re-emits each unshipped entry to OTel Logs
3. Marks successfully shipped entries as shipped
4. Sets `gateway.is_ready = True`

`gateway.startup()` must complete before serving requests. If called on a
`GatewayNotReady` gateway, both `get_tools()` and `execute()` raise
`GatewayNotReady`.

### Health endpoints

```python
from aiohttp import web

async def health_live(request):
    """Liveness — is the process alive?"""
    return web.Response(text="ok")

async def health_ready(request):
    """Readiness — is Ferrata ready to serve requests?"""
    if gateway.is_ready:
        return web.Response(text="ready")
    return web.Response(status=503, text="starting")

app = web.Application()
app.router.add_get("/health/live", health_live)
app.router.add_get("/health/ready", health_ready)
```

Kubernetes readiness probe configuration:

```yaml
readinessProbe:
  httpGet:
    path: /health/ready
    port: 8080
  initialDelaySeconds: 5
  periodSeconds: 5
  failureThreshold: 12   # 60s total startup budget for WAL replay
```

The readiness probe prevents traffic reaching the instance until WAL replay
completes. This is especially important for rolling deploys — a restarting instance
is removed from the load balancer rotation until it is ready.

### Lambda init phase

```python
# Runs once at container init — before any handler invocation
gateway = build_gateway()
asyncio.run(gateway.startup())   # WAL replay happens here

def handler(event, context):
    # gateway.is_ready is always True here
    return asyncio.run(handle_request(event))
```

Lambda's init phase runs to completion before any invocation — no special readiness
handling needed. The function simply won't receive traffic until init finishes.

### Shutdown

```python
await gateway.shutdown()
```

Sets `is_ready = False`. No in-flight request draining — the host process handles
that via SIGTERM handling. Call `shutdown()` after your HTTP server has stopped
accepting new connections.

---

## 6. LangChain and LangGraph integration

### LangChain — tool selection and execution

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage

llm = ChatOpenAI(model="gpt-4o")
tenant_id = "biz_unit_a"
user_message = "get the contract for Apex Capital"

# Step 1: Get tools for this tenant and message
tools = await gateway.get_tools(
    tenant_id=tenant_id,
    message=user_message,
    request_id=request_id,
)

# Step 2: Bind tools to LLM and invoke
llm_with_tools = llm.bind_tools([t.to_openai_format() for t in tools])
response = await llm_with_tools.ainvoke([HumanMessage(content=user_message)])

# Step 3: Execute each tool call Ferrata's pipeline
messages = [HumanMessage(content=user_message), response]
for tool_call in response.tool_calls:
    result = await gateway.execute(
        tenant_id=tenant_id,
        tool_call=ToolCall(
            name=tool_call["name"],
            args=tool_call["args"],
            id=tool_call["id"],
        ),
        message=user_message,
        tool_fn=TOOL_REGISTRY[tool_call["name"]],
        request_id=request_id,
    )
    messages.append(ToolMessage(
        content=result.normalised_result or result.final_result.error_message,
        tool_call_id=tool_call["id"],
    ))

# Step 4: Final LLM call with tool results
final_response = await llm_with_tools.ainvoke(messages)
```

### LangGraph — Ferrata as a node

Ferrata fits cleanly as a node in a LangGraph graph. The graph handles
orchestration (which tools to call, in what order, multi-step planning). Ferrata
handles governance (who can call what, with what arguments, subject to what limits).

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
import operator

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    tenant_id: str
    user_id: str | None

async def call_llm(state: AgentState) -> AgentState:
    tools = await gateway.get_tools(
        tenant_id=state["tenant_id"],
        message=state["messages"][-1].content,
    )
    llm_with_tools = llm.bind_tools([t.to_openai_format() for t in tools])
    response = await llm_with_tools.ainvoke(state["messages"])
    return {"messages": [response]}

async def execute_tools(state: AgentState) -> AgentState:
    last_message = state["messages"][-1]
    tool_messages = []

    for tool_call in last_message.tool_calls:
        result = await gateway.execute(
            tenant_id=state["tenant_id"],
            tool_call=ToolCall(
                name=tool_call["name"],
                args=tool_call["args"],
                id=tool_call["id"],
            ),
            message=state["messages"][0].content,
            tool_fn=TOOL_REGISTRY[tool_call["name"]],
            user_id=state["user_id"],
        )
        tool_messages.append(ToolMessage(
            content=result.normalised_result or result.final_result.error_message,
            tool_call_id=tool_call["id"],
        ))

    return {"messages": tool_messages}

def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

# Build graph
graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("tools", execute_tools)
graph.set_entry_point("llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("tools", "llm")

agent = graph.compile()
```

### Handling VALIDATION_ERROR self-correction in LangGraph

When Ferrata returns `VALIDATION_ERROR`, the LLM needs to see the error and
self-correct. In a LangGraph loop this happens automatically — the `ToolMessage`
carries the validation error as content, the LLM reads it, and the next `call_llm`
invocation sends corrected arguments.

```python
async def execute_tools(state: AgentState) -> AgentState:
    last_message = state["messages"][-1]
    tool_messages = []

    for tool_call in last_message.tool_calls:
        attempt = state.get("attempt_number", {}).get(tool_call["id"], 1)
        result = await gateway.execute(
            tenant_id=state["tenant_id"],
            tool_call=ToolCall(...),
            message=state["messages"][0].content,
            tool_fn=TOOL_REGISTRY[tool_call["name"]],
            attempt_number=attempt,
        )
        if result.pending_retry:
            # Pass attempt count forward — RetryManager tracks it
            state.setdefault("attempt_number", {})[tool_call["id"]] = \
                result.next_attempt_number

        tool_messages.append(ToolMessage(
            content=result.normalised_result or result.final_result.error_message,
            tool_call_id=tool_call["id"],
        ))

    return {"messages": tool_messages}
```

---

## 7. From demo to production

The FinCorp demo (`examples/fincorp_demo.py`) uses in-memory and mock components
throughout. This section maps each mock to its production replacement.

### Component swap table

| Demo component | Production replacement | Notes |
|---|---|---|
| `FinCorpEmbedder` (keyword vectors) | `OpenAIEmbedder(model="text-embedding-3-small")` or `LocalEmbedder(model="all-MiniLM-L6-v2")` | Run `ferrata embed --config ferrata_tools.yaml` to pre-compute tool embeddings |
| `InMemoryTenantToolRepository` | `SQLiteTenantToolRepository` (single instance) or `PostgresTenantToolRepository` (multi-instance) | Migrate tool definitions to DB at deploy time |
| `NoWAL` (default) | `SQLiteAuditWAL(path="./ferrata_audit.wal")` | One line change — path is configurable |
| `NoRedactionPolicy` (default) | `BlocklistRedactionPolicy(fields=["ssn", "api_key", "credit_card"])` | Add all PII field names relevant to your tools |
| Mock tool functions | Real async functions calling DBs and APIs | Tool functions are plain Python — no Ferrata APIs |
| `TradingBudgetProvider` (simulated) | Real budget provider querying your billing system | Implement `BudgetProvider.get_budget_status()` |

### What does not change

The demo and production use identical:

- `ToolGateway` constructor and public API
- `ContractIDValidator`, `SQLInjectionSanitizer`, `HRPermissionChecker` — these are
  production-quality code already, not mocks
- Pipeline order, error handling, and governance rules
- Test suite — all 480 tests remain valid against production configuration

### Embedding migration

When switching embedding models (e.g. from `LocalEmbedder` to `OpenAIEmbedder`),
re-embed all tools before restarting the gateway:

```bash
# Re-embed with new model
ferrata embed --config ferrata_tools.yaml --force

# Validate before deploy
ferrata embed --config ferrata_tools.yaml --check

# Pre-warm serverless snapshot
ferrata embed --config ferrata_tools.yaml --snapshot
```

If the gateway starts with a mismatched model, it throws `EmbeddingModelMismatchError`
at startup with a clear message indicating which model was used for existing embeddings
and which is currently configured.

### Checklist: demo → production

```
[ ] Replace InMemoryTenantToolRepository with persistent backend
[ ] Replace NoWAL with SQLiteAuditWAL or PostgresAuditWAL
[ ] Configure BlocklistRedactionPolicy with PII field names
[ ] Run 'ferrata embed' to pre-compute tool embeddings
[ ] Set default_timeout appropriate for your downstream APIs
[ ] Configure OTel exporter endpoint
[ ] Set up /health/ready endpoint
[ ] Add K8s readiness probe (or Lambda init equivalent)
[ ] Review NoRedactionPolicy startup WARNING in logs
[ ] Review NoWAL startup WARNING in logs
[ ] Document that NoAuthenticator is intentional (if used)
```

---

## 8. Plugin statefulness reference

Relevant for multi-instance and serverless deployments. Plugins that rely on
in-process state require external shared backends when running more than one instance.

| Plugin | Stateless? | Shared backend needed for multi-instance? |
|---|---|---|
| `SchemaValidator` | Yes | No |
| `RetryManager` | Yes | No |
| `TenantIsolation` | Partially | Yes — shared tool repository |
| `SemanticRouter` | Partially | Yes — shared embedding cache |
| `ExecutionSandbox` | Partially | Yes — shared AtomicCounter for rate limiting |
| `UsageTracker` | No | Yes — shared OTel collector endpoint |
| `AuditLogger` | No | Yes — shared WAL backend |

**The safe default for any multi-instance deployment:** every `InMemory*` component
must be replaced with a shared external backend. `InMemory*` components are correct
in a single Python process (asyncio prevents race conditions within one process)
but produce incorrect results when multiple instances each maintain their own
in-process state.

---

*Ferrata Document 3: Infrastructure & Integration · v1.0 · March 2026*
