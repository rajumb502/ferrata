"""
examples/fincorp_demo.py

FinCorp — Ferrata Reference Implementation

A realistic three-tenant financial services deployment demonstrating:

  Tenants:
    biz_unit_legal    — contracts, compliance, counterparty tools
    biz_unit_trading  — market data, portfolio, positions tools
    biz_unit_hr       — employee and payroll tools (user_id required)

  Features exercised:
    ✓ Three tenants with distinct tool sets + two shared tools
    ✓ Custom TypeValidator  — ContractIDValidator (CT-NNNN format)
    ✓ InputSanitizer        — blocks SQL injection patterns in free-text
    ✓ PermissionChecker     — HR tools require user_id
    ✓ Date coercion         — US date → ISO 8601 via USDateValidator
    ✓ Budget enforcement    — trading desk has a per-call budget check
    ✓ Timeout override      — slow market data tool has a longer timeout
    ✓ Output truncation     — large report tool is size-capped
    ✓ Validation failure    — structured error returned to LLM

Run from the project root:
    python3 examples/fincorp_demo.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import os
import uuid
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import AlertLevel, FunctionResultStatus
from ferrata.core.models import (
    BudgetStatus,
    PermissionResult,
    RequestOptions,
    SanitizationResult,
    ToolCall,
    ToolDefinition,
)
from ferrata.gateway import ToolGateway
from ferrata.plugins.defaults import InMemoryTenantToolRepository
from ferrata.plugins.interfaces import (
    BudgetProvider,
    EmbeddingBackend,
    InputSanitizer,
    PermissionChecker,
    TypeValidator,
)


# ═══════════════════════════════════════════════════════════════════
#  Fake EmbeddingBackend
#  In production: OpenAIEmbedder, CohereEmbedder, or LocalEmbedder
# ═══════════════════════════════════════════════════════════════════

class FinCorpEmbedder(EmbeddingBackend):
    """
    Deterministic embedder for the demo.
    Maps tool categories to orthogonal unit vectors so that
    query intent routes to the right tools.

    Query categories:
      "contract"   → [1, 0, 0, 0, 0]
      "market"     → [0, 1, 0, 0, 0]
      "employee"   → [0, 0, 1, 0, 0]
      "compliance" → [0, 0, 0, 1, 0]
      "portfolio"  → [0, 0, 0, 0, 1]
    """

    _KEYWORD_VECTORS = {
        "contract":     [1.0, 0.0, 0.0, 0.0, 0.0],
        "counterparty": [1.0, 0.0, 0.0, 0.0, 0.0],
        "compliance":   [0.0, 0.0, 0.0, 1.0, 0.0],
        "market":       [0.0, 1.0, 0.0, 0.0, 0.0],
        "ticker":       [0.0, 1.0, 0.0, 0.0, 0.0],
        "price":        [0.0, 1.0, 0.0, 0.0, 0.0],
        "portfolio":    [0.0, 0.0, 0.0, 0.0, 1.0],
        "position":     [0.0, 0.0, 0.0, 0.0, 1.0],
        "employee":     [0.0, 0.0, 1.0, 0.0, 0.0],
        "payroll":      [0.0, 0.0, 1.0, 0.0, 0.0],
        "salary":       [0.0, 0.0, 1.0, 0.0, 0.0],
        "report":       [0.5, 0.0, 0.0, 0.5, 0.0],
    }
    _DEFAULT = [0.2, 0.2, 0.2, 0.2, 0.2]

    def _vectorise(self, text: str) -> list[float]:
        text_lower = text.lower()
        for keyword, vec in self._KEYWORD_VECTORS.items():
            if keyword in text_lower:
                return vec
        return self._DEFAULT

    async def embed(self, text: str) -> list[float]:
        return self._vectorise(text)

    @property
    def model_id(self) -> str:
        return "fincorp-demo-embedder-v1"


# ═══════════════════════════════════════════════════════════════════
#  Custom TypeValidator — ContractIDValidator
# ═══════════════════════════════════════════════════════════════════

class ContractIDValidator(TypeValidator):
    """
    Validates contract IDs match the FinCorp format: CT-NNNN
    Example valid: CT-1234, CT-9999
    Example invalid: C-1234, CONTRACT-001, 1234
    """

    _PATTERN = re.compile(r"^CT-\d{4}$")

    def can_handle(self, field_schema: dict) -> bool:
        return field_schema.get("x-ferrata-validator") == "fincorp_contract_id"

    def validate(self, value) -> tuple[bool, list[str]]:
        if not isinstance(value, str):
            return False, [f"Contract ID must be a string, got {type(value).__name__}."]
        if self._PATTERN.match(value.strip()):
            return True, []
        return False, [
            f"'{value}' is not a valid FinCorp contract ID. "
            f"Expected format: CT-NNNN (e.g. CT-1234). "
            f"Contract IDs have exactly 4 digits."
        ]

    def transform(self, value) -> str:
        return value.strip().upper()


# ═══════════════════════════════════════════════════════════════════
#  InputSanitizer — SQL injection guard for free-text fields
# ═══════════════════════════════════════════════════════════════════

class SQLInjectionSanitizer(InputSanitizer):
    """
    Blocks common SQL injection patterns in any string argument.
    Protects tools that pass arguments to database queries.
    """

    _SQL_PATTERNS = re.compile(
        r"(\bSELECT\b|\bDROP\b|\bINSERT\b|\bDELETE\b|\bUPDATE\b"
        r"|--|;.*--|UNION\s+SELECT|'\s*OR\s*')",
        re.IGNORECASE,
    )

    async def sanitize(self, function_name: str, arguments: dict) -> SanitizationResult:
        for field, value in arguments.items():
            if isinstance(value, str) and self._SQL_PATTERNS.search(value):
                return SanitizationResult(
                    allowed=False,
                    reason=(
                        f"Potential SQL injection detected in field '{field}' "
                        f"for tool '{function_name}'. Request blocked."
                    ),
                )
        return SanitizationResult(allowed=True)


# ═══════════════════════════════════════════════════════════════════
#  PermissionChecker — HR tools require user_id
# ═══════════════════════════════════════════════════════════════════

class HRPermissionChecker(PermissionChecker):
    """
    HR tools require a user_id — anonymous callers are denied.
    Also enforces that employees can only view their own records.
    """

    _HR_TOOLS = {"get_employee_profile", "get_payroll_summary", "get_headcount_report"}

    async def check(
        self,
        tenant_id: str,
        user_id: str | None,
        function_name: str,
        arguments: dict,
    ) -> PermissionResult:
        if function_name not in self._HR_TOOLS:
            return PermissionResult(allowed=True)

        if user_id is None:
            return PermissionResult(
                allowed=False,
                reason="HR tools require an authenticated user_id.",
            )

        # Employees can only view their own profile (managers can view all)
        if function_name == "get_employee_profile":
            requested_id = arguments.get("employee_id")
            is_manager = user_id.startswith("mgr_")
            if requested_id and not is_manager and requested_id != user_id:
                return PermissionResult(
                    allowed=False,
                    reason=(
                        f"User '{user_id}' is not permitted to view profile "
                        f"for employee '{requested_id}'."
                    ),
                )

        return PermissionResult(allowed=True)


# ═══════════════════════════════════════════════════════════════════
#  BudgetProvider — Trading desk has a $10k daily call budget
# ═══════════════════════════════════════════════════════════════════

class TradingBudgetProvider(BudgetProvider):
    """
    Simple demo budget provider.
    In production this would query your spend tracking system.
    """

    def __init__(self, daily_limit_usd: float = 10_000.0):
        self._limit = daily_limit_usd
        self._spent: dict[str, float] = {}

    def record_spend(self, tenant_id: str, amount_usd: float) -> None:
        self._spent[tenant_id] = self._spent.get(tenant_id, 0.0) + amount_usd

    async def get_budget_status(self, tenant_id: str) -> BudgetStatus:
        spent = self._spent.get(tenant_id, 0.0)
        ratio = spent / self._limit

        if ratio >= 1.0:
            return BudgetStatus(
                alert_level=AlertLevel.CRITICAL,
                current_usage={"spent_usd": spent, "limit_usd": self._limit},
                message=f"Daily budget exhausted: ${spent:.0f} / ${self._limit:.0f}",
            )
        if ratio >= 0.8:
            return BudgetStatus(
                alert_level=AlertLevel.WARNING,
                current_usage={"spent_usd": spent, "limit_usd": self._limit},
                message=f"Daily budget at {ratio*100:.0f}%: ${spent:.0f} / ${self._limit:.0f}",
            )
        return BudgetStatus(
            alert_level=AlertLevel.NONE,
            current_usage={"spent_usd": spent, "limit_usd": self._limit},
        )


# ═══════════════════════════════════════════════════════════════════
#  Tool definitions
# ═══════════════════════════════════════════════════════════════════

def make_tool(
    name: str,
    description: str,
    tenant_ids: list[str],
    schema: dict,
    timeout_override: float | None = None,
    max_output_size_kb: int | None = None,
) -> ToolDefinition:
    import dataclasses
    tool = ToolDefinition(
        tool_id=str(uuid.uuid4()),
        name=name,
        version=1,
        checksum=ToolDefinition.compute_checksum(name, description, ()),
        description=description,
        tags=(),
        input_schema=schema,
        output_schema=None,
        owner="fincorp",
        tenant_ids=tuple(tenant_ids),
    )
    if timeout_override is not None:
        tool = dataclasses.replace(tool, timeout_override=timeout_override)
    if max_output_size_kb is not None:
        tool = dataclasses.replace(tool, max_output_size_kb=max_output_size_kb)
    return tool


TOOLS = [

    # ── Legal tools ──────────────────────────────────────────────────────────

    make_tool(
        name="get_contract",
        description="Retrieve a contract by its FinCorp contract ID. Returns terms, parties, status, and value.",
        tenant_ids=["biz_unit_legal", "biz_unit_trading"],
        schema={
            "properties": {
                "contract_id": {
                    "type": "string",
                    "x-ferrata-validator": "fincorp_contract_id",
                    "description": "FinCorp contract ID in format CT-NNNN",
                },
                "include_amendments": {
                    "type": "boolean",
                    "description": "Include amendment history",
                },
            },
            "required": ["contract_id"],
        },
    ),

    make_tool(
        name="search_contracts",
        description="Search contracts by counterparty name, status, or date range.",
        tenant_ids=["biz_unit_legal"],
        schema={
            "properties": {
                "counterparty": {"type": "string", "description": "Counterparty name (partial match)"},
                "status":       {"type": "string", "enum": ["active", "expired", "pending", "terminated"]},
                "from_date":    {"type": "string", "x-ferrata-validator": "us_date", "description": "From date MM/DD/YYYY"},
                "to_date":      {"type": "string", "x-ferrata-validator": "us_date", "description": "To date MM/DD/YYYY"},
                "limit":        {"type": "integer", "description": "Max results (default 20)"},
            },
        },
    ),

    make_tool(
        name="get_counterparty",
        description="Get counterparty details including KYC status and relationship history.",
        tenant_ids=["biz_unit_legal", "biz_unit_trading"],
        schema={
            "properties": {
                "counterparty_id": {"type": "string", "description": "Internal counterparty ID"},
                "include_history": {"type": "boolean"},
            },
            "required": ["counterparty_id"],
        },
    ),

    make_tool(
        name="get_compliance_status",
        description="Check compliance status for a contract or counterparty. Returns sanctions screening, KYC, and regulatory flags.",
        tenant_ids=["biz_unit_legal", "biz_unit_trading"],
        schema={
            "properties": {
                "entity_id":   {"type": "string", "description": "Contract ID (CT-NNNN) or counterparty ID"},
                "entity_type": {"type": "string", "enum": ["contract", "counterparty"]},
                "check_date":  {"type": "string", "format": "date", "description": "Date for point-in-time check (YYYY-MM-DD)"},
            },
            "required": ["entity_id", "entity_type"],
        },
    ),

    make_tool(
        name="generate_compliance_report",
        description="Generate a full compliance report for a given period. Large output — may be truncated.",
        tenant_ids=["biz_unit_legal"],
        schema={
            "properties": {
                "from_date": {"type": "string", "format": "date"},
                "to_date":   {"type": "string", "format": "date"},
                "scope":     {"type": "string", "enum": ["sanctions", "kyc", "all"]},
            },
            "required": ["from_date", "to_date", "scope"],
        },
        max_output_size_kb=30,  # compliance reports can be large — cap at 30KB
    ),

    # ── Trading tools ─────────────────────────────────────────────────────────

    make_tool(
        name="get_market_data",
        description="Get real-time market data for a security. Includes price, volume, bid/ask.",
        tenant_ids=["biz_unit_trading"],
        schema={
            "properties": {
                "ticker":    {"type": "string", "description": "Ticker symbol (e.g. AAPL, MSFT)"},
                "exchange":  {"type": "string", "enum": ["NYSE", "NASDAQ", "LSE", "TSX"]},
                "fields":    {"type": "array", "items": {"type": "string"}, "description": "Fields to return"},
            },
            "required": ["ticker"],
        },
        timeout_override=60.0,  # Bloomberg/Reuters APIs can be slow
    ),

    make_tool(
        name="get_portfolio_summary",
        description="Get portfolio summary including total value, P&L, and top positions.",
        tenant_ids=["biz_unit_trading"],
        schema={
            "properties": {
                "portfolio_id": {"type": "string", "description": "Portfolio identifier"},
                "as_of_date":   {"type": "string", "format": "date", "description": "Valuation date (YYYY-MM-DD)"},
                "currency":     {"type": "string", "enum": ["USD", "GBP", "EUR", "JPY"], "description": "Reporting currency"},
            },
            "required": ["portfolio_id"],
        },
    ),

    make_tool(
        name="get_position",
        description="Get current position for a specific security in a portfolio.",
        tenant_ids=["biz_unit_trading"],
        schema={
            "properties": {
                "portfolio_id": {"type": "string"},
                "ticker":       {"type": "string"},
                "as_of_date":   {"type": "string", "format": "date"},
            },
            "required": ["portfolio_id", "ticker"],
        },
    ),

    make_tool(
        name="get_risk_metrics",
        description="Calculate risk metrics (VaR, Sharpe, drawdown) for a portfolio.",
        tenant_ids=["biz_unit_trading"],
        schema={
            "properties": {
                "portfolio_id": {"type": "string"},
                "metric":       {"type": "string", "enum": ["var_95", "var_99", "sharpe", "max_drawdown", "all"]},
                "lookback_days":{"type": "integer", "description": "Lookback period in days (default 252)"},
            },
            "required": ["portfolio_id", "metric"],
        },
    ),

    # ── HR tools ──────────────────────────────────────────────────────────────

    make_tool(
        name="get_employee_profile",
        description="Get employee profile including role, department, and contact information.",
        tenant_ids=["biz_unit_hr"],
        schema={
            "properties": {
                "employee_id": {"type": "string", "description": "Employee ID"},
                "fields":      {"type": "array", "items": {"type": "string"}, "description": "Fields to include"},
            },
            "required": ["employee_id"],
        },
    ),

    make_tool(
        name="get_payroll_summary",
        description="Get payroll summary for an employee or department.",
        tenant_ids=["biz_unit_hr"],
        schema={
            "properties": {
                "employee_id":  {"type": "string"},
                "department":   {"type": "string"},
                "period":       {"type": "string", "enum": ["current_month", "ytd", "last_year"]},
            },
        },
    ),

    make_tool(
        name="get_headcount_report",
        description="Get headcount report by department, level, or location.",
        tenant_ids=["biz_unit_hr"],
        schema={
            "properties": {
                "group_by":   {"type": "string", "enum": ["department", "level", "location"]},
                "as_of_date": {"type": "string", "format": "date"},
            },
            "required": ["group_by"],
        },
    ),

    # ── Shared tools (all tenants) ────────────────────────────────────────────

    make_tool(
        name="get_fx_rate",
        description="Get FX exchange rate between two currencies.",
        tenant_ids=["biz_unit_legal", "biz_unit_trading", "biz_unit_hr"],
        schema={
            "properties": {
                "from_currency": {"type": "string", "description": "ISO 4217 code (e.g. USD)"},
                "to_currency":   {"type": "string", "description": "ISO 4217 code (e.g. GBP)"},
                "as_of_date":    {"type": "string", "format": "date"},
            },
            "required": ["from_currency", "to_currency"],
        },
    ),

    make_tool(
        name="get_calendar",
        description="Get trading or business calendar for a market or jurisdiction.",
        tenant_ids=["biz_unit_legal", "biz_unit_trading", "biz_unit_hr"],
        schema={
            "properties": {
                "market":   {"type": "string", "enum": ["NYSE", "LSE", "TSX", "global"]},
                "year":     {"type": "integer"},
            },
            "required": ["market"],
        },
    ),
]


# ═══════════════════════════════════════════════════════════════════
#  Mock tool implementations
#  In production these call real APIs, databases, etc.
# ═══════════════════════════════════════════════════════════════════

async def get_contract(contract_id: str, include_amendments: bool = False) -> dict:
    return {
        "contract_id": contract_id,
        "status": "active",
        "counterparty": "Apex Capital Ltd",
        "value_usd": 4_500_000,
        "start_date": "2023-01-15",
        "end_date": "2025-01-14",
        "governing_law": "English Law",
        "amendments": [{"date": "2023-06-01", "summary": "Rate adjustment"}] if include_amendments else [],
    }

async def search_contracts(
    counterparty: str | None = None,
    status: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    limit: int = 20,
) -> dict:
    return {
        "results": [
            {"contract_id": "CT-1234", "counterparty": "Apex Capital Ltd", "status": "active", "value_usd": 4_500_000},
            {"contract_id": "CT-5678", "counterparty": "Meridian Fund", "status": "active", "value_usd": 2_100_000},
        ],
        "total": 2,
        "filters_applied": {"counterparty": counterparty, "status": status, "from_date": from_date},
    }

async def get_counterparty(counterparty_id: str, include_history: bool = False) -> dict:
    return {
        "counterparty_id": counterparty_id,
        "name": "Apex Capital Ltd",
        "kyc_status": "verified",
        "sanctions_clear": True,
        "relationship_since": "2019-03-01",
        "total_exposure_usd": 12_000_000,
    }

async def get_compliance_status(entity_id: str, entity_type: str, check_date: str | None = None) -> dict:
    return {
        "entity_id": entity_id,
        "entity_type": entity_type,
        "sanctions_clear": True,
        "kyc_complete": True,
        "regulatory_flags": [],
        "last_reviewed": "2024-11-01",
        "next_review_due": "2025-11-01",
    }

async def generate_compliance_report(from_date: str, to_date: str, scope: str) -> dict:
    # Generates a large report — will be truncated by SchemaValidator
    entries = [
        {"date": f"2024-{m:02d}-01", "entity": f"ENTITY-{i:04d}", "status": "compliant"}
        for m in range(1, 13)
        for i in range(1, 50)
    ]
    return {
        "report_type": scope,
        "period": {"from": from_date, "to": to_date},
        "total_entities": len(entries),
        "compliant": len(entries),
        "flagged": 0,
        "entries": entries,
    }

async def get_market_data(ticker: str, exchange: str = "NYSE", fields: list | None = None) -> dict:
    return {
        "ticker": ticker,
        "exchange": exchange,
        "price": 185.50,
        "change_pct": +1.23,
        "volume": 45_231_000,
        "bid": 185.48,
        "ask": 185.52,
        "market_cap_bn": 2_847.3,
        "timestamp": "2024-12-01T16:00:00Z",
    }

async def get_portfolio_summary(portfolio_id: str, as_of_date: str | None = None, currency: str = "USD") -> dict:
    return {
        "portfolio_id": portfolio_id,
        "as_of_date": as_of_date or "2024-12-01",
        "currency": currency,
        "total_value": 125_400_000,
        "daily_pnl": +340_000,
        "ytd_return_pct": +12.4,
        "top_positions": [
            {"ticker": "AAPL", "value": 8_200_000, "weight_pct": 6.5},
            {"ticker": "MSFT", "value": 7_900_000, "weight_pct": 6.3},
            {"ticker": "NVDA", "value": 6_100_000, "weight_pct": 4.9},
        ],
    }

async def get_position(portfolio_id: str, ticker: str, as_of_date: str | None = None) -> dict:
    return {
        "portfolio_id": portfolio_id,
        "ticker": ticker,
        "shares": 44_000,
        "avg_cost": 155.20,
        "current_price": 185.50,
        "unrealised_pnl": 1_333_200,
        "weight_pct": 6.5,
    }

async def get_risk_metrics(portfolio_id: str, metric: str, lookback_days: int = 252) -> dict:
    return {
        "portfolio_id": portfolio_id,
        "metric": metric,
        "lookback_days": lookback_days,
        "var_95": -1_254_000,
        "var_99": -1_876_000,
        "sharpe": 1.42,
        "max_drawdown_pct": -8.3,
    }

async def get_employee_profile(employee_id: str, fields: list | None = None) -> dict:
    return {
        "employee_id": employee_id,
        "name": "Sarah Chen",
        "title": "Senior Analyst",
        "department": "Quantitative Research",
        "location": "New York",
        "start_date": "2021-03-15",
        "manager_id": "mgr_jsmith",
    }

async def get_payroll_summary(
    employee_id: str | None = None,
    department: str | None = None,
    period: str = "current_month",
) -> dict:
    return {
        "period": period,
        "employee_id": employee_id,
        "department": department,
        "base_salary": 145_000,
        "bonus_ytd": 22_000,
        "total_compensation": 167_000,
    }

async def get_headcount_report(group_by: str, as_of_date: str | None = None) -> dict:
    return {
        "as_of_date": as_of_date or "2024-12-01",
        "group_by": group_by,
        "total_headcount": 847,
        "breakdown": {
            "Technology": 213,
            "Trading": 156,
            "Legal & Compliance": 89,
            "Risk": 74,
            "Operations": 315,
        },
    }

async def get_fx_rate(from_currency: str, to_currency: str, as_of_date: str | None = None) -> dict:
    rates = {"USD/GBP": 0.785, "USD/EUR": 0.921, "GBP/USD": 1.274, "EUR/USD": 1.086}
    pair = f"{from_currency}/{to_currency}"
    return {
        "pair": pair,
        "rate": rates.get(pair, 1.0),
        "as_of_date": as_of_date or "2024-12-01",
        "source": "ECB",
    }

async def get_calendar(market: str, year: int | None = None) -> dict:
    return {
        "market": market,
        "year": year or 2024,
        "trading_days": 252,
        "holidays": ["2024-01-01", "2024-12-25", "2024-12-26"],
    }

# Map tool names to their async functions
TOOL_FUNCTIONS: dict[str, object] = {
    "get_contract":            get_contract,
    "search_contracts":        search_contracts,
    "get_counterparty":        get_counterparty,
    "get_compliance_status":   get_compliance_status,
    "generate_compliance_report": generate_compliance_report,
    "get_market_data":         get_market_data,
    "get_portfolio_summary":   get_portfolio_summary,
    "get_position":            get_position,
    "get_risk_metrics":        get_risk_metrics,
    "get_employee_profile":    get_employee_profile,
    "get_payroll_summary":     get_payroll_summary,
    "get_headcount_report":    get_headcount_report,
    "get_fx_rate":             get_fx_rate,
    "get_calendar":            get_calendar,
}


# ═══════════════════════════════════════════════════════════════════
#  Gateway setup
# ═══════════════════════════════════════════════════════════════════

async def build_gateway() -> ToolGateway:
    repo = InMemoryTenantToolRepository()
    for tool in TOOLS:
        repo.register_tool(tool, tenant_ids=list(tool.tenant_ids))

    budget_provider = TradingBudgetProvider(daily_limit_usd=10_000.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateway = ToolGateway(
            repository=repo,
            embedding_backend=FinCorpEmbedder(),
            permission_checker=HRPermissionChecker(),
            budget_provider=budget_provider,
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

    # Pre-load tool embeddings (Tool Registry would do this at startup)
    embedder = FinCorpEmbedder()
    for tool in TOOLS:
        vec = await embedder.embed(tool.description)
        gateway._semantic_router.store_embedding(tool.tool_id, vec)

    return gateway, budget_provider


# ═══════════════════════════════════════════════════════════════════
#  Demo runner
# ═══════════════════════════════════════════════════════════════════

def separator(title: str) -> None:
    print(f"\n{'═' * 65}")
    print(f"  {title}")
    print(f"{'═' * 65}")

def show_result(result, label: str = "Result") -> None:
    status = result.final_result.status.value if result.final_result else "UNKNOWN"
    icon = "✓" if result.succeeded else "✗"
    print(f"\n  {icon} {label}: {status}")
    if result.succeeded and result.normalised_result:
        try:
            parsed = json.loads(result.normalised_result)
            print(f"    {json.dumps(parsed, indent=4)[:400]}")
        except json.JSONDecodeError:
            # Truncated output — not valid JSON, show raw prefix
            print(f"    {result.normalised_result[:300]}...")
    elif result.final_result and result.final_result.error_message:
        msg = result.final_result.error_message
        print(f"    Error: {msg[:200]}")
    if result.retry_count:
        print(f"    Retries: {result.retry_count}")
    if result.was_truncated:
        print(f"    ⚠ Output was truncated")


async def run_demo():
    print("\n" + "═" * 65)
    print("  FinCorp — Ferrata Reference Implementation")
    print("═" * 65)

    gateway, budget_provider = await build_gateway()
    await gateway.startup()

    print(f"\n  Gateway ready. {len(TOOLS)} tools registered across 3 tenants.")


    # ── Demo 1: Legal tenant — get_tools ─────────────────────────────────────
    separator("1. get_tools() — Legal tenant, contract query")

    tools = await gateway.get_tools(
        tenant_id="biz_unit_legal",
        message="get the contract for Apex Capital",
    )
    print(f"\n  Query: 'get the contract for Apex Capital'")
    print(f"  Tenant: biz_unit_legal")
    print(f"  Selected {len(tools)} tools:")
    for t in tools:
        print(f"    • {t.name}")


    # ── Demo 2: Legal tenant — successful contract retrieval ─────────────────
    separator("2. execute() — Legal tenant, valid contract ID")

    result = await gateway.execute(
        tenant_id="biz_unit_legal",
        tool_call=ToolCall(
            name="get_contract",
            args={"contract_id": "CT-1234", "include_amendments": True},
            id=str(uuid.uuid4()),
        ),
        message="get contract CT-1234 with amendments",
        tool_fn=get_contract,
    )
    show_result(result, "get_contract(CT-1234)")


    # ── Demo 3: Legal tenant — invalid contract ID (validator rejects) ────────
    separator("3. execute() — Custom validator rejects malformed contract ID")

    result_bad_id = await gateway.execute(
        tenant_id="biz_unit_legal",
        tool_call=ToolCall(
            name="get_contract",
            args={"contract_id": "CONTRACT-001"},  # wrong format
            id=str(uuid.uuid4()),
        ),
        message="get contract CONTRACT-001",
        tool_fn=get_contract,
    )
    show_result(result_bad_id, "get_contract(CONTRACT-001)")
    if result_bad_id.final_result:
        print(f"  → LLM receives structured error to self-correct")


    # ── Demo 4: Legal tenant — date coercion (US → ISO 8601) ─────────────────
    separator("4. execute() — US date coerced to ISO 8601 automatically")

    result_date = await gateway.execute(
        tenant_id="biz_unit_legal",
        tool_call=ToolCall(
            name="search_contracts",
            args={"from_date": "01/15/2024", "to_date": "12/31/2024", "status": "active"},
            id=str(uuid.uuid4()),
        ),
        message="search active contracts from Jan to Dec 2024",
        tool_fn=search_contracts,
    )
    show_result(result_date, "search_contracts (US dates coerced)")


    # ── Demo 5: Tenant isolation — trading can't call HR tools ───────────────
    separator("5. Tenant isolation — trading tenant cannot see HR tools")

    tools_trading = await gateway.get_tools(
        tenant_id="biz_unit_trading",
        message="get employee salary information",
    )
    print(f"\n  Query: 'get employee salary information'")
    print(f"  Tenant: biz_unit_trading")
    print(f"  Selected {len(tools_trading)} tools (HR tools excluded by isolation):")
    for t in tools_trading:
        print(f"    • {t.name}")
    hr_visible = any(t.name in {"get_employee_profile", "get_payroll_summary"} for t in tools_trading)
    print(f"\n  HR tools visible to trading tenant: {hr_visible} ✓" if not hr_visible else "  ✗ ISOLATION FAILURE")


    # ── Demo 6: Trading tenant — successful market data ───────────────────────
    separator("6. execute() — Trading tenant, market data (60s timeout)")

    result_mkt = await gateway.execute(
        tenant_id="biz_unit_trading",
        tool_call=ToolCall(
            name="get_market_data",
            args={"ticker": "AAPL", "exchange": "NASDAQ"},
            id=str(uuid.uuid4()),
        ),
        message="get Apple stock price",
        tool_fn=get_market_data,
    )
    show_result(result_mkt, "get_market_data(AAPL)")


    # ── Demo 7: HR tool — permission denied without user_id ──────────────────
    separator("7. execute() — HR tool denied without user_id")

    result_no_uid = await gateway.execute(
        tenant_id="biz_unit_hr",
        tool_call=ToolCall(
            name="get_employee_profile",
            args={"employee_id": "emp_12345"},
            id=str(uuid.uuid4()),
        ),
        message="get employee profile",
        tool_fn=get_employee_profile,
        user_id=None,  # anonymous — should be denied
    )
    show_result(result_no_uid, "get_employee_profile (no user_id)")


    # ── Demo 8: HR tool — success with valid user_id ──────────────────────────
    separator("8. execute() — HR tool succeeds with authenticated manager")

    result_mgr = await gateway.execute(
        tenant_id="biz_unit_hr",
        tool_call=ToolCall(
            name="get_employee_profile",
            args={"employee_id": "emp_12345"},
            id=str(uuid.uuid4()),
        ),
        message="get employee profile",
        tool_fn=get_employee_profile,
        user_id="mgr_jsmith",  # manager — can view all employees
    )
    show_result(result_mgr, "get_employee_profile (manager)")


    # ── Demo 9: SQL injection blocked by sanitizer ────────────────────────────
    separator("9. execute() — SQL injection blocked by InputSanitizer")

    result_sql = await gateway.execute(
        tenant_id="biz_unit_legal",
        tool_call=ToolCall(
            name="search_contracts",
            args={"counterparty": "Apex' OR '1'='1'; DROP TABLE contracts--"},
            id=str(uuid.uuid4()),
        ),
        message="search contracts",
        tool_fn=search_contracts,
    )
    show_result(result_sql, "search_contracts (SQL injection attempt)")


    # ── Demo 10: Large compliance report truncated ────────────────────────────
    separator("10. execute() — Large output truncated at 30KB")

    result_report = await gateway.execute(
        tenant_id="biz_unit_legal",
        tool_call=ToolCall(
            name="generate_compliance_report",
            args={"from_date": "2024-01-01", "to_date": "2024-12-31", "scope": "all"},
            id=str(uuid.uuid4()),
        ),
        message="generate full compliance report for 2024",
        tool_fn=generate_compliance_report,
    )
    show_result(result_report, "generate_compliance_report")
    output_kb = len(result_report.normalised_result.encode()) / 1024 if result_report.normalised_result else 0
    print(f"  Output size: {output_kb:.1f}KB (capped at 30KB)")


    # ── Demo 11: Budget WARNING then CRITICAL ─────────────────────────────────
    separator("11. Budget enforcement — WARNING then CRITICAL")

    # Record spend to trigger warning
    budget_provider.record_spend("biz_unit_trading", 8_500.0)
    gateway._usage_tracker.invalidate_budget_cache("biz_unit_trading")

    result_warn = await gateway.execute(
        tenant_id="biz_unit_trading",
        tool_call=ToolCall(
            name="get_portfolio_summary",
            args={"portfolio_id": "PORT-001"},
            id=str(uuid.uuid4()),
        ),
        message="get portfolio summary",
        tool_fn=get_portfolio_summary,
    )
    print(f"\n  Spend at $8,500 / $10,000 (85%) — WARNING level")
    show_result(result_warn, "get_portfolio_summary (budget WARNING)")

    # Exhaust budget
    budget_provider.record_spend("biz_unit_trading", 2_000.0)
    gateway._usage_tracker.invalidate_budget_cache("biz_unit_trading")

    result_crit = await gateway.execute(
        tenant_id="biz_unit_trading",
        tool_call=ToolCall(
            name="get_market_data",
            args={"ticker": "MSFT"},
            id=str(uuid.uuid4()),
        ),
        message="get Microsoft stock price",
        tool_fn=get_market_data,
    )
    print(f"\n  Spend at $10,500 / $10,000 (105%) — CRITICAL level")
    show_result(result_crit, "get_market_data (budget CRITICAL)")


    # ── Demo 12: Shared tool — FX rate accessible to all tenants ─────────────
    separator("12. Shared tool — FX rate accessible to all three tenants")

    for tenant_id in ["biz_unit_legal", "biz_unit_trading", "biz_unit_hr"]:
        result_fx = await gateway.execute(
            tenant_id=tenant_id,
            tool_call=ToolCall(
                name="get_fx_rate",
                args={"from_currency": "USD", "to_currency": "GBP"},
                id=str(uuid.uuid4()),
            ),
            message="convert USD to GBP",
            tool_fn=get_fx_rate,
        )
        icon = "✓" if result_fx.succeeded else "✗"
        note = " (budget still CRITICAL from demo 11)" if tenant_id == "biz_unit_trading" and not result_fx.succeeded else ""
        print(f"  {icon} {tenant_id}: {result_fx.final_result.status.value}{note}")


    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'═' * 65}")
    print(f"  FinCorp demo complete.")
    print(f"{'═' * 65}\n")


if __name__ == "__main__":
    asyncio.run(run_demo())
