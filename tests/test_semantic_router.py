"""
ferrata/tests/test_semantic_router.py

Ferrata — SemanticRouter Tests

Run from the project root:
    python3 tests/test_semantic_router.py
"""

import asyncio
import math
import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ferrata.core.enums import RouterError
from ferrata.core.models import (
    CallContext,
    CallResult,
    RequestOptions,
    ToolCall,
    ToolDefinition,
)
from ferrata.plugins.defaults import InMemoryEmbeddingCache, InMemoryTenantToolRepository
from ferrata.plugins.interfaces import EmbeddingBackend
from ferrata.plugins.semantic_router import (
    SemanticRouter,
    RoutingFailed,
    _cosine_similarity,
    _rank_and_filter,
    _nucleus_select,
)
from ferrata.plugins.tenant_isolation import TenantIsolation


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

def approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_tool(name: str, tool_id: str | None = None) -> ToolDefinition:
    tid = tool_id or str(uuid.uuid4())
    return ToolDefinition(
        tool_id=tid,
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

def make_context(
    tools: list[ToolDefinition],
    message: str = "what is the status",
    routing_context: str | None = None,
    options: RequestOptions | None = None,
) -> CallContext:
    ctx = CallContext(
        tenant_id="tenant_a",
        user_id=None,
        request_id=str(uuid.uuid4()),
        message=message,
        tool_call=ToolCall(name=tools[0].name if tools else "noop", args={}, id="call-1"),
        options=options or RequestOptions(),
        routing_context=routing_context,
    )
    ctx.all_tenant_tools = tools
    return ctx


class FakeEmbedder(EmbeddingBackend):
    """
    Deterministic test embedder.
    Returns a fixed vector per tool name so we control similarity scores exactly.
    """

    def __init__(self, vectors: dict[str, list[float]], query_vector: list[float] | None = None):
        self._vectors = vectors
        self._query_vector = query_vector or [1.0, 0.0, 0.0]
        self._call_count = 0

    async def embed(self, text: str) -> list[float]:
        self._call_count += 1
        if text in self._vectors:
            return self._vectors[text]
        return self._query_vector

    @property
    def model_id(self) -> str:
        return "fake-embedder-v1"


class BrokenEmbedder(EmbeddingBackend):
    async def embed(self, text: str) -> list[float]:
        raise ConnectionError("Embedding service down")

    @property
    def model_id(self) -> str:
        return "broken"


# ─── Pure function tests (no I/O) ────────────────────────────────────────────

section("_cosine_similarity — pure math, no I/O")

test("identical vectors have similarity 1.0",
     approx(_cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0))

test("opposite vectors have similarity -1.0",
     approx(_cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0))

test("orthogonal vectors have similarity 0.0",
     approx(_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0))

test("zero vector returns 0.0 (no division by zero)",
     approx(_cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0))

# 45-degree angle: cos(45°) = √2/2 ≈ 0.707
test("45-degree angle ≈ 0.707",
     approx(_cosine_similarity([1.0, 0.0], [1.0, 1.0]), 1.0 / math.sqrt(2), tol=1e-5))

try:
    _cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])
    test("dimension mismatch raises ValueError", False)
except ValueError:
    test("dimension mismatch raises ValueError", True)


section("_rank_and_filter — top-K, min_similarity, safety net, top_p")

tools = [make_tool(f"tool_{i}", tool_id=f"t{i}") for i in range(6)]

# Scores: tool_0=0.9, tool_1=0.8, tool_2=0.7, tool_3=0.5, tool_4=0.3, tool_5=0.1
scored = list(zip(tools, [0.9, 0.8, 0.7, 0.5, 0.3, 0.1]))

# Basic top-K
result = _rank_and_filter(scored, max_tools=3, min_similarity=0.0, always_include_top=0, top_p=None)
test("top-K=3 returns exactly 3 tools", len(result) == 3)
test("top-K: rank 1 is highest scoring tool", result[0].tool.name == "tool_0")
test("top-K: rank 2 is second highest", result[1].tool.name == "tool_1")
test("top-K: rank 3 is third highest", result[2].tool.name == "tool_2")
test("ranks are 1-based", [rt.rank for rt in result] == [1, 2, 3])
test("scores are preserved", approx(result[0].similarity_score, 0.9))

# min_similarity filter
result_filtered = _rank_and_filter(
    scored, max_tools=10, min_similarity=0.6, always_include_top=0, top_p=None
)
test("min_similarity=0.6 keeps only tools with score >= 0.6",
     len(result_filtered) == 3)
test("min_similarity: lowest kept score is exactly 0.7",
     approx(result_filtered[-1].similarity_score, 0.7))

# Safety net (always_include_top) overrides min_similarity
result_safety = _rank_and_filter(
    scored, max_tools=10, min_similarity=0.95, always_include_top=2, top_p=None
)
test("safety net: always_include_top=2 keeps top 2 even when all below min_similarity",
     len(result_safety) == 2)
test("safety net: top tool is still rank 1",
     result_safety[0].tool.name == "tool_0")

# max_tools is a hard ceiling — even safety net + remainder is capped
result_capped = _rank_and_filter(
    scored, max_tools=2, min_similarity=0.0, always_include_top=3, top_p=None
)
test("max_tools hard ceiling: always_include_top=3 but max_tools=2 → 2 results",
     len(result_capped) == 2)

# Empty scored list
result_empty = _rank_and_filter([], max_tools=10, min_similarity=0.0, always_include_top=3, top_p=None)
test("empty scored list returns empty result", result_empty == [])

# All tools below min_similarity with no safety net
result_all_below = _rank_and_filter(
    scored, max_tools=10, min_similarity=0.99, always_include_top=0, top_p=None
)
test("all tools below min_similarity with safety_net=0 → empty result",
     result_all_below == [])


section("_nucleus_select — top-p filtering")

# Scores: 0.9, 0.8, 0.7, 0.5, 0.3, 0.1
# Total = 3.3
# Normalised: 0.273, 0.242, 0.212, 0.152, 0.091, 0.030
# Cumulative: 0.273, 0.515, 0.727 ...

# top_p=0.5 → need cumulative > 0.5 → first 2 tools (0.273 + 0.242 = 0.515)
result_nucleus = _nucleus_select(scored, top_p=0.5)
test("top_p=0.5 selects 2 tools (cumulative just exceeds 0.5)",
     len(result_nucleus) == 2)
test("nucleus: top scoring tool is first", result_nucleus[0][0].name == "tool_0")

# top_p=0.99 → needs almost all cumulative probability → many tools
result_large = _nucleus_select(scored, top_p=0.99)
test("top_p=0.99 selects most tools", len(result_large) >= 5)

# top_p=0.01 → just the top tool
result_tiny = _nucleus_select(scored, top_p=0.01)
test("top_p=0.01 selects just 1 tool", len(result_tiny) == 1)

# All zero scores — graceful handling
zero_scored = list(zip(tools[:3], [0.0, 0.0, 0.0]))
result_zero = _nucleus_select(zero_scored, top_p=0.5)
test("zero scores: nucleus returns all tools (can't normalise)", len(result_zero) == 3)


# ─── Integration tests (with I/O) ────────────────────────────────────────────

async def run_async_tests():

    section("SemanticRouter — happy path with pre-loaded embeddings")

    tool_a = make_tool("get_contract", tool_id="ta")
    tool_b = make_tool("get_market_data", tool_id="tb")
    tool_c = make_tool("get_weather", tool_id="tc")

    # query vector points toward tool_a
    query_vec = [1.0, 0.0, 0.0]
    embedder = FakeEmbedder(
        vectors={"what is the contract status": query_vec},
        query_vector=query_vec,
    )

    router = SemanticRouter(
        embedding_backend=embedder,
        max_tools=5,
        min_similarity=0.0,
        always_include_top=1,
    )

    # Pre-load embeddings (as Tool Registry would do at startup)
    router.store_embedding("ta", [1.0, 0.0, 0.0])   # perfect match to query
    router.store_embedding("tb", [0.0, 1.0, 0.0])   # orthogonal — low similarity
    router.store_embedding("tc", [-1.0, 0.0, 0.0])  # opposite — negative similarity

    ctx = make_context(
        [tool_a, tool_b, tool_c],
        message="what is the contract status",
    )
    result_ctx = await router.before_call(ctx)

    test("selected_tools is populated", len(result_ctx.selected_tools) > 0)
    test("tool_a ranked first (highest similarity to query)",
         result_ctx.selected_tools[0].tool.name == "get_contract")
    test("similarity score for top tool ≈ 1.0",
         approx(result_ctx.selected_tools[0].similarity_score, 1.0, tol=1e-5))
    test("decision appended", len(result_ctx.plugin_decisions) == 1)
    test("decision action is SELECTED",
         result_ctx.plugin_decisions[0].action == "SELECTED")
    test("decision detail mentions tool count",
         "3 tool(s)" in result_ctx.plugin_decisions[0].detail)


    section("SemanticRouter — routing_context overrides message for embedding")

    embedder2 = FakeEmbedder(
        vectors={
            "raw user message which is long and ambiguous": [0.0, 1.0, 0.0],
            "get contract": [1.0, 0.0, 0.0],  # routing_context — clear intent
        },
        query_vector=[1.0, 0.0, 0.0],
    )
    router2 = SemanticRouter(embedding_backend=embedder2)
    router2.store_embedding("ta", [1.0, 0.0, 0.0])
    router2.store_embedding("tb", [0.0, 1.0, 0.0])

    # Without routing_context — uses message
    ctx_no_rc = make_context(
        [tool_a, tool_b],
        message="raw user message which is long and ambiguous",
        routing_context=None,
    )
    embedder2._call_count = 0
    await router2.before_call(ctx_no_rc)
    test("without routing_context: tool_b ranks first (message matches tool_b vector)",
         ctx_no_rc.selected_tools[0].tool.name == "get_market_data")

    # With routing_context — uses routing_context instead of message
    ctx_with_rc = make_context(
        [tool_a, tool_b],
        message="raw user message which is long and ambiguous",
        routing_context="get contract",
    )
    await router2.before_call(ctx_with_rc)
    test("with routing_context: tool_a ranks first (routing_context matches tool_a vector)",
         ctx_with_rc.selected_tools[0].tool.name == "get_contract")


    section("SemanticRouter — empty tool set short-circuit")

    router3 = SemanticRouter(embedding_backend=FakeEmbedder({}))
    ctx_empty = make_context([], message="anything")
    await router3.before_call(ctx_empty)
    test("empty all_tenant_tools → selected_tools is empty list",
         ctx_empty.selected_tools == [])
    test("decision action is EMPTY for empty tool set",
         ctx_empty.plugin_decisions[0].action == "EMPTY")
    test("embedding backend NOT called for empty tool set",
         router3._backend._call_count == 0)


    section("SemanticRouter — embedding failure is fatal (RoutingFailed)")

    broken_router = SemanticRouter(embedding_backend=BrokenEmbedder())
    ctx_broken = make_context([tool_a], message="anything")
    try:
        await broken_router.before_call(ctx_broken)
        test("broken embedder should raise RoutingFailed", False)
    except RoutingFailed as e:
        test("broken embedder raises RoutingFailed", True)
        test("error code is EMBEDDING_FAILED", e.error == RouterError.EMBEDDING_FAILED)


    section("SemanticRouter — cache miss falls back gracefully (non-fatal)")

    # Router with NO pre-loaded embeddings and a broken cache
    from ferrata.plugins.interfaces import EmbeddingCache as EmbCacheABC

    class BrokenCache(EmbCacheABC):
        async def get(self, tool_id: str, version: int) -> list[float] | None:
            raise ConnectionError("Cache down")
        async def set(self, tool_id: str, version: int, embedding: list[float]) -> None:
            pass
        async def get_version_hash(self) -> str | None:
            return None

    cache_miss_router = SemanticRouter(
        embedding_backend=FakeEmbedder({}, query_vector=[1.0, 0.0]),
        cache=BrokenCache(),
    )
    # No embeddings pre-loaded, broken cache → tools get score 0.0
    ctx_miss = make_context([tool_a, tool_b], message="test")
    await cache_miss_router.before_call(ctx_miss)  # should NOT raise
    test("broken cache is non-fatal — pipeline continues",
         ctx_miss.plugin_decisions[0].action == "SELECTED")
    # All scores are 0.0 — always_include_top=3 saves them
    test("tools with missing embeddings get score 0.0",
         all(rt.similarity_score == 0.0 for rt in ctx_miss.selected_tools))


    section("SemanticRouter — per-request options override gateway defaults")

    # Gateway defaults: max_tools=10, min_similarity=0.0
    opts_router = SemanticRouter(
        embedding_backend=FakeEmbedder({}, query_vector=[1.0, 0.0]),
        max_tools=10,
        min_similarity=0.0,
        always_include_top=0,
    )
    many_tools = [make_tool(f"tool_{i}", tool_id=f"mt{i}") for i in range(8)]
    for t in many_tools:
        opts_router.store_embedding(t.tool_id, [1.0, 0.0])  # all identical — all score 1.0

    # Per-request max_tools=3 overrides gateway default of 10
    opts = RequestOptions(max_tools=3)
    ctx_opts = make_context(many_tools, options=opts)
    await opts_router.before_call(ctx_opts)
    test("per-request max_tools=3 caps at 3 even with 8 tools available",
         len(ctx_opts.selected_tools) == 3)

    # Per-request min_similarity=0.99 — all tools score 1.0, so all pass
    opts2 = RequestOptions(min_similarity=0.99)
    ctx_opts2 = make_context(many_tools, options=opts2)
    await opts_router.before_call(ctx_opts2)
    test("per-request min_similarity=0.99 keeps tools scoring 1.0",
         len(ctx_opts2.selected_tools) == 8)


    section("SemanticRouter — top_p nucleus selection end-to-end")

    # 4 tools with very different scores — confident routing
    t1, t2, t3, t4 = [make_tool(f"t{i}", tool_id=f"np{i}") for i in range(4)]
    # query = [1,0,0]
    # t1: [1,0,0] → score 1.0 (dominant)
    # t2: [0.1,0.99,0] → score ~0.1
    # t3: [0.05,0,0.99] → score ~0.05
    # t4: [-0.5,0.5,0.7] → score negative
    nucleus_router = SemanticRouter(
        embedding_backend=FakeEmbedder({}, query_vector=[1.0, 0.0, 0.0]),
        max_tools=10,
        min_similarity=0.0,
        always_include_top=0,
        top_p=0.7,  # confident routing should select just 1 tool
    )
    nucleus_router.store_embedding(t1.tool_id, [1.0, 0.0, 0.0])
    nucleus_router.store_embedding(t2.tool_id, [0.1, 0.99, 0.0])
    nucleus_router.store_embedding(t3.tool_id, [0.05, 0.0, 0.99])
    nucleus_router.store_embedding(t4.tool_id, [-0.5, 0.5, 0.7])

    ctx_nucleus = make_context([t1, t2, t3, t4])
    await nucleus_router.before_call(ctx_nucleus)
    test("top_p=0.7 with dominant tool → selects only 1 tool (confident routing)",
         len(ctx_nucleus.selected_tools) == 1)
    test("top_p: dominant tool is the selected one", ctx_nucleus.selected_tools[0].tool == t1)


    section("SemanticRouter — after_call is a passthrough")

    router_at = SemanticRouter(embedding_backend=FakeEmbedder({}))
    result = CallResult(request_id="req-1")
    returned = router_at.after_call(make_context([]), result)
    test("after_call returns result unchanged", returned is result)


    section("SemanticRouter — configuration validation")

    try:
        SemanticRouter(embedding_backend=None)
        test("None embedding_backend should raise ValueError", False)
    except ValueError:
        test("None embedding_backend raises ValueError", True)

    try:
        SemanticRouter(
            embedding_backend=FakeEmbedder({}),
            top_p=0.0,
        )
        test("top_p=0.0 should raise ValueError", False)
    except ValueError:
        test("top_p=0.0 raises ValueError", True)

    try:
        SemanticRouter(
            embedding_backend=FakeEmbedder({}),
            min_similarity=1.5,
        )
        test("min_similarity=1.5 should raise ValueError", False)
    except ValueError:
        test("min_similarity=1.5 raises ValueError", True)


asyncio.run(run_async_tests())

print(f"\n{'═' * 60}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'═' * 60}\n")

if failed > 0:
    sys.exit(1)
