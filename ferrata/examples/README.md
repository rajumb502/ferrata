# FinCorp Demo

A runnable end-to-end reference implementation of Ferrata using a fictional
financial services company with three business units, 14 tools, and a realistic
set of governance requirements.

Two example files are included:

| File | What it shows | Dependencies |
|---|---|---|
| `fincorp_demo.py` | Full pipeline end-to-end, no LLM | None — plain Python |
| `fincorp_langchain.py` | Ferrata wired into a real Gemini agent loop | `langchain-google-genai`, `langchain-core` |

---

## fincorp_demo.py

No external dependencies. Everything runs in-process with mock tool functions
and an in-memory repository. Run from the project root:

```bash
python3 examples/fincorp_demo.py
```

## fincorp_langchain.py

Wires the same FinCorp tools into a real LangChain agent loop using Google Gemini.
The LLM makes real tool calls; Ferrata enforces all governance in between.

### Setup

```bash
# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # Mac/Linux
# .venv\Scripts\activate         # Windows

# Install LangChain dependencies
pip install langchain-google-genai langchain-core

# Set your Gemini API key
export GOOGLE_API_KEY=your_key_here

# Run
python3 examples/fincorp_langchain.py
```

### Switching LLM providers

Change one line in `fincorp_langchain.py` — everything else stays the same:

```python
# Google Gemini (default)
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key)

# Anthropic Claude
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-4-6")

# OpenAI
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")

# Ollama (local, no API key needed)
from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3.1")
```

Ferrata's governance layer — validation, permissions, budget, sanitization, audit —
is identical regardless of which LLM is in the loop.

---

## The scenario

**FinCorp** is a mid-size financial services firm. Three business units each
have their own LLM assistant, but they share a single Ferrata gateway. Each
unit can only see and call the tools it's permitted to use.

### Tenants and their tools

| Tenant | Tools |
|---|---|
| `biz_unit_legal` | `get_contract`, `search_contracts`, `get_counterparty`, `get_compliance_status`, `generate_compliance_report` |
| `biz_unit_trading` | `get_market_data`, `get_portfolio_summary`, `get_position`, `get_risk_metrics` |
| `biz_unit_hr` | `get_employee_profile`, `get_payroll_summary`, `get_headcount_report` |
| All three | `get_fx_rate`, `get_calendar` |

Legal and Trading also share `get_contract`, `get_counterparty`, and
`get_compliance_status` — tools that both teams need but HR should never see.

---

## What fincorp_demo.py covers

**1 — `get_tools()` with semantic routing**
The legal tenant asks about a contract. The `FinCorpEmbedder` maps the query
to a contract-domain vector, and `SemanticRouter` returns the 7 most relevant
tools from the legal tenant's permitted set.

**2 — Full pipeline happy path**
A well-formed `get_contract` call flows through all 7 plugins and returns the
contract record. Shows the baseline: authentication → isolation → routing →
validation → sandbox → execution → retry → usage → audit.

**3 — Custom validator rejects a malformed contract ID**
The LLM sends `CONTRACT-001` instead of the required `CT-NNNN` format. The
`ContractIDValidator` (a custom `TypeValidator` registered at gateway startup)
rejects it with a structured error that tells the LLM exactly what format is
expected. The LLM can self-correct and retry.

**4 — US date coercion to ISO 8601**
The LLM sends `01/15/2024` (MM/DD/YYYY). The built-in `USDateValidator`
recognises it as a valid US date and coerces it to `2024-01-15` before the
tool function ever sees the argument. The tool receives clean data; the LLM
never needs to know the internal date format.

**5 — Tenant isolation**
The trading tenant asks about employee salaries. Even though the query
*semantically* matches HR tools, `TenantIsolation` has already scoped the
tool set to trading-only — HR tools are simply not in scope and cannot be
selected or called, regardless of intent.

**6 — Per-tool timeout override**
`get_market_data` is backed by a slow external API (Bloomberg/Reuters in
production). The tool is registered with `timeout_override=60.0`, which
takes precedence over the gateway's 30-second default for this tool only.

**7 — PermissionChecker denies anonymous caller**
HR tools require an authenticated `user_id`. An anonymous request (no
`user_id`) is denied by `HRPermissionChecker` before the tool executes.
The denial reason is logged internally but the caller receives only a
generic "permission denied" — the internal reason is never exposed.

**8 — PermissionChecker allows authenticated manager**
The same HR tool succeeds when called with `user_id="mgr_jsmith"`.
Managers can view any employee profile; regular employees can only view
their own. This argument-level permission check happens inside
`HRPermissionChecker.check()`.

**9 — SQL injection blocked by InputSanitizer**
The LLM sends `Apex' OR '1'='1'; DROP TABLE contracts--` as a counterparty
search string. The `SQLInjectionSanitizer` detects the pattern and blocks
the call before it reaches the tool function. The structured error tells the
LLM the request was rejected — not why, to avoid hinting at the detection
logic.

**10 — Large output truncated**
`generate_compliance_report` returns 588 entries — well over the 30KB limit
configured on the tool. `SchemaValidator.after_call()` truncates the output
at 30KB and appends a notice telling the LLM what happened and that it should
request a more specific query. The tool itself succeeded; only the response
to the LLM is trimmed.

**11 — Budget WARNING then CRITICAL**
The `TradingBudgetProvider` tracks simulated daily API spend. At 85% of the
$10,000 daily limit, the gateway logs a warning but lets the call proceed.
Once the limit is exceeded, `UsageTracker.before_call()` raises `BudgetBlocked`
and the tool never executes. This is the one case where an "observer" plugin
blocks the pipeline.

**12 — Shared tools respect per-tenant budget state**
`get_fx_rate` is available to all three tenants. Legal and HR succeed. Trading
is still blocked — the CRITICAL budget state from Demo 11 persists in the cache.
This shows that budget enforcement is per-tenant, not per-tool: a tenant that
hits CRITICAL cannot call *any* tool, even shared ones.

---

## What fincorp_langchain.py covers

**1 — Multi-step contract query**
The LLM determines it needs two tool calls to answer the question (contract
status + KYC check), calls both, and synthesises a single answer. Shows
Ferrata working inside a real agentic loop.

**2 — LLM self-correction after validation error**
The user mentions a contract ID in an ambiguous way. The LLM's first tool call
uses the wrong format; Ferrata's `ContractIDValidator` rejects it with a
structured error. The LLM reads the error, corrects the format, and retries —
all within the same agent loop, without the user seeing the failure.

**3 — Cross-tool synthesis**
The user asks for a portfolio value in GBP. The LLM calls `get_portfolio_summary`
(USD) and `get_fx_rate` (USD→GBP), then calculates and presents the GBP equivalent.

**4 — Permission denial explained gracefully**
An anonymous user asks for an employee profile. Ferrata denies the call.
The LLM receives the denial as a tool result and explains to the user that
authentication is required — without revealing why internally.

**5 — Tenant isolation enforced by Ferrata, explained by LLM**
The trading tenant asks about HR data. The tools simply aren't in scope —
`TenantIsolation` never exposes them. The LLM correctly tells the user it
doesn't have access to that information.

**6 — SQL injection blocked, LLM requests clean input**
A malicious-looking search string is blocked by `SQLInjectionSanitizer`.
The LLM receives the error and politely asks the user to rephrase.

---

## Key components

### FinCorpEmbedder
A deterministic fake embedder that maps tool descriptions and queries to
5-dimensional vectors by keyword. In production, replace with
`OpenAIEmbedder(model="text-embedding-3-small")` or
`LocalEmbedder(model="all-MiniLM-L6-v2")`.

### ContractIDValidator
A custom `TypeValidator` registered at gateway startup as `"fincorp_contract_id"`.
Tool schemas reference it via `"x-ferrata-validator": "fincorp_contract_id"`.
Validates the `CT-NNNN` format and rejects anything else with a message the
LLM can use to self-correct.

### SQLInjectionSanitizer
An `InputSanitizer` that scans all string arguments for common SQL injection
patterns. Runs after type validation, before the tool executes. Blocks with
a reason that is returned to the LLM but does not reveal the detection pattern.

### HRPermissionChecker
A `PermissionChecker` that enforces two rules: HR tools require `user_id`, and
employees can only view their own profiles (managers can view all). Runs inside
`ExecutionSandbox` after sanitization. Denial reasons are logged internally and
never returned to the caller.

### TradingBudgetProvider
A `BudgetProvider` that tracks simulated USD spend against a configurable daily
limit. Returns `NONE`, `WARNING`, or `CRITICAL` alert levels. Ferrata acts on
the level; the business rules (thresholds, spend tracking) live entirely in the
provider.

---

## Gateway configuration summary

```python
gateway = ToolGateway(
    repository=repo,                              # InMemoryTenantToolRepository
    embedding_backend=FinCorpEmbedder(),
    permission_checker=HRPermissionChecker(),
    budget_provider=TradingBudgetProvider(daily_limit_usd=10_000),
    input_sanitizer=SQLInjectionSanitizer(),
    custom_validators=[("fincorp_contract_id", ContractIDValidator())],
    default_timeout=30.0,
    max_tools=8,
    min_similarity=0.0,
    always_include_top=3,
    max_output_size_kb=30,
    max_input_size_kb=64,
    coerce=True,
)
```

All governance logic — validation, permissions, budget, sanitization —
is configured once at startup. Individual tool functions know nothing about
Ferrata. They are plain async Python functions that receive clean, validated
arguments and return a dict.

---

## Replacing mock components for production

| Component | Demo | Production |
|---|---|---|
| `FinCorpEmbedder` | Keyword vectors | `OpenAIEmbedder` or `LocalEmbedder` |
| `InMemoryTenantToolRepository` | In-memory | `SQLiteTenantToolRepository` or `PostgresTenantToolRepository` |
| `NoWAL` (default) | No persistence | `SQLiteAuditWAL` or `PostgresAuditWAL` |
| `NoRedactionPolicy` (default) | Passthrough | `BlocklistRedactionPolicy` with PII field names |
| `TradingBudgetProvider` | Simulated spend | Real spend tracker querying your billing system |
| Mock tool functions | Return static dicts | Real async functions calling databases and APIs |
