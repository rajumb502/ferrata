"""
ferrata/plugins/semantic_router.py

Ferrata — Plugin 2: SemanticRouter

Answers one question per call:
  "Which tools from this tenant's permitted set are most relevant
   for this user's intent right now?"

Narrows all_tenant_tools (set by TenantIsolation) down to selected_tools —
the ranked, filtered subset that gets sent to the LLM.

Spec reference: Document 2 (Plugin Spec), Section 2.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime
from typing import Any

from ferrata.core.enums import RouterError
from ferrata.core.models import (
    CallContext,
    CallResult,
    EmbeddingSnapshot,
    PluginDecision,
    RankedTool,
    ToolDefinition,
    VectorSearchResult,
)
from ferrata.plugins.defaults import InMemoryEmbeddingCache
from ferrata.plugins.interfaces import (
    EmbeddingBackend,
    EmbeddingCache,
    SnapshotBackend,
    VectorStoreBackend,
)

logger = logging.getLogger(__name__)

# Threshold for switching from in-memory cosine to vector store
VECTOR_STORE_TOOL_THRESHOLD = 100


class RoutingFailed(Exception):
    """
    Raised when SemanticRouter cannot complete routing.
    Only raised for fatal errors — cache/snapshot failures are non-fatal.
    Caught by the gateway — caller receives a structured error response.
    """

    def __init__(self, error: RouterError, detail: str) -> None:
        self.error = error
        self.detail = detail
        super().__init__(f"[{error.value}] {detail}")


class SemanticRouter:
    """
    Plugin 2: SemanticRouter

    Usage:
        router = SemanticRouter(
            embedding_backend=LocalEmbedder(),
            cache=InMemoryEmbeddingCache(),   # optional
            snapshot_backend=None,             # optional, for serverless
            vector_store=None,                 # optional, for 100+ tools
            max_tools=15,
            min_similarity=0.0,
            always_include_top=3,
            top_p=None,
        )
    """

    def __init__(
        self,
        embedding_backend: EmbeddingBackend,
        cache: EmbeddingCache | None = None,
        snapshot_backend: SnapshotBackend | None = None,
        vector_store: VectorStoreBackend | None = None,
        max_tools: int = 15,
        min_similarity: float = 0.0,
        always_include_top: int = 3,
        top_p: float | None = None,
    ) -> None:
        """
        embedding_backend:  Required. Shared with Tool Registry — same model for both.
        cache:              Optional. In-memory by default.
        snapshot_backend:   Optional. For serverless cold start optimisation.
        vector_store:       Optional. For deployments with 100+ tools per tenant.
        max_tools:          Hard ceiling on selected tools. Always applied. Default 15.
        min_similarity:     Similarity floor — tools below this score are excluded.
                            Default 0.0 (no floor). Must be in [0.0, 1.0].
        always_include_top: Safety net — always include top N tools regardless of
                            min_similarity. Default 3. Set to 0 to disable.
        top_p:              Nucleus selection threshold. If set, select the smallest
                            set of tools whose cumulative normalised score exceeds top_p.
                            Must be in (0.0, 1.0]. None = straight top-K (default).
        """
        if embedding_backend is None:
            raise ValueError("SemanticRouter requires an EmbeddingBackend")
        if not (0.0 <= min_similarity <= 1.0):
            raise ValueError("min_similarity must satisfy 0.0 <= value <= 1.0")
        if top_p is not None and not (0.0 < top_p <= 1.0):
            raise ValueError(
                "top_p must satisfy 0.0 < value <= 1.0 "
                "(cannot be 0.0 — a nucleus of zero probability selects no tools)"
            )
        if max_tools < 1:
            raise ValueError("max_tools must be >= 1")
        if always_include_top < 0:
            raise ValueError("always_include_top must be >= 0")

        self._backend = embedding_backend
        self._cache = cache or InMemoryEmbeddingCache()
        self._snapshot = snapshot_backend
        self._vector_store = vector_store
        self._max_tools = max_tools
        self._min_similarity = min_similarity
        self._always_include_top = always_include_top
        self._top_p = top_p

        # In-process store of pre-loaded embeddings: tool_id → vector
        # Populated at first call or after cold-start load
        self._embeddings: dict[str, list[float]] = {}

    # ─── Public API ───────────────────────────────────────────────────────────

    async def before_call(self, ctx: CallContext) -> CallContext:
        """
        Narrow all_tenant_tools → selected_tools using semantic similarity.
        Populates ctx.selected_tools and appends a PluginDecision.

        Raises RoutingFailed only for fatal errors (embedding API failure).
        Cache/snapshot failures are non-fatal — logged as warnings, pipeline continues.
        """
        started_at = time.monotonic()

        # ── Step 1: Empty tool set short-circuit ─────────────────────────────
        if not ctx.all_tenant_tools:
            latency_ms = (time.monotonic() - started_at) * 1000
            ctx.selected_tools = []
            ctx.append_decision(PluginDecision(
                plugin_name="SemanticRouter",
                action="EMPTY",
                detail="all_tenant_tools is empty — no tools to route.",
                timestamp=datetime.utcnow(),
                latency_ms=latency_ms,
            ))
            return ctx

        # ── Step 2: Resolve effective config (options ?? gateway defaults) ───
        opts = ctx.options
        max_tools = opts.max_tools if opts.max_tools is not None else self._max_tools
        min_similarity = opts.min_similarity if opts.min_similarity is not None else self._min_similarity
        always_include_top = opts.always_include_top if opts.always_include_top is not None else self._always_include_top
        top_p = opts.top_p if opts.top_p is not None else self._top_p

        # ── Step 3: Determine embedding query (routing_context ?? message) ───
        query_text = ctx.routing_context if ctx.routing_context else ctx.message

        try:
            query_embedding = await self._backend.embed(query_text)
        except Exception as exc:
            logger.error(
                "SemanticRouter: embedding failed for request %s: %s",
                ctx.request_id, exc,
            )
            raise RoutingFailed(
                RouterError.EMBEDDING_FAILED,
                f"Embedding backend failed: {type(exc).__name__}: {exc}",
            ) from exc

        # ── Step 4: Retrieve tool embeddings and compute scores ───────────────
        try:
            scored = await self._score_tools(
                ctx.all_tenant_tools,
                query_embedding,
                ctx.tenant_id,
                max_tools,
            )
        except RoutingFailed:
            raise
        except Exception as exc:
            # Unexpected error — treat as routing failed
            logger.error(
                "SemanticRouter: unexpected error scoring tools for request %s: %s",
                ctx.request_id, exc,
            )
            raise RoutingFailed(
                RouterError.EMBEDDING_FAILED,
                f"Tool scoring failed unexpectedly: {type(exc).__name__}",
            ) from exc

        # ── Steps 5-6: Rank and filter ────────────────────────────────────────
        ranked = _rank_and_filter(
            scored=scored,
            max_tools=max_tools,
            min_similarity=min_similarity,
            always_include_top=always_include_top,
            top_p=top_p,
        )

        # ── Step 7: Populate CallContext ──────────────────────────────────────
        latency_ms = (time.monotonic() - started_at) * 1000
        ctx.selected_tools = ranked

        top_summary = ", ".join(
            f"{rt.tool.name} ({rt.similarity_score:.2f})"
            for rt in ranked[:3]
        )
        detail = (
            f"Selected {len(ranked)} of {len(ctx.all_tenant_tools)} tool(s). "
            f"Top: {top_summary}." if ranked else
            f"Selected 0 of {len(ctx.all_tenant_tools)} tool(s) — "
            f"all below min_similarity={min_similarity:.2f}."
        )

        ctx.append_decision(PluginDecision(
            plugin_name="SemanticRouter",
            action="SELECTED",
            detail=detail,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        ))

        logger.debug(
            "SemanticRouter: selected %d/%d tools for request %s (%.1fms)",
            len(ranked), len(ctx.all_tenant_tools), ctx.request_id, latency_ms,
        )

        return ctx

    def after_call(self, ctx: CallContext, result: CallResult) -> CallResult:
        """Passthrough — all SemanticRouter work happens in before_call."""
        return result

    def store_embedding(self, tool_id: str, embedding: list[float]) -> None:
        """
        Store a pre-computed tool embedding in the in-process store.
        Called by the Tool Registry at registration time (or during startup load).
        """
        self._embeddings[tool_id] = embedding

    def remove_embedding(self, tool_id: str) -> None:
        """Remove a tool's embedding (called when tool is deactivated)."""
        self._embeddings.pop(tool_id, None)

    # ─── Internal ─────────────────────────────────────────────────────────────

    async def _score_tools(
        self,
        tools: list[ToolDefinition],
        query_embedding: list[float],
        tenant_id: str,
        max_tools: int,
    ) -> list[tuple[ToolDefinition, float]]:
        """
        Return (tool, similarity_score) pairs for all tools.

        Routing:
          - 100+ tools AND vector_store configured → ANN search (skip in-memory)
          - Otherwise → in-process cosine similarity
        """
        if self._vector_store and len(tools) >= VECTOR_STORE_TOOL_THRESHOLD:
            return await self._score_via_vector_store(
                tools, query_embedding, tenant_id, max_tools
            )

        return await self._score_in_memory(tools, query_embedding)

    async def _score_via_vector_store(
        self,
        tools: list[ToolDefinition],
        query_embedding: list[float],
        tenant_id: str,
        max_tools: int,
    ) -> list[tuple[ToolDefinition, float]]:
        """
        Use vector store for ANN search (100+ tools path).
        Falls back to in-memory if vector store fails.
        """
        try:
            results: list[VectorSearchResult] = await self._vector_store.query(
                query_embedding, top_k=max_tools, tenant_id=tenant_id
            )
        except Exception as exc:
            logger.warning(
                "SemanticRouter: vector store unavailable, falling back to in-memory: %s", exc
            )
            # Non-fatal if we have all_tenant_tools to fall back to
            return await self._score_in_memory(tools, query_embedding)

        # Map vector store results back to ToolDefinition objects
        tool_by_id = {t.tool_id: t for t in tools}
        scored = []
        for vsr in results:
            tool = tool_by_id.get(vsr.tool_id)
            if tool:
                scored.append((tool, vsr.similarity_score))

        return scored

    async def _score_in_memory(
        self,
        tools: list[ToolDefinition],
        query_embedding: list[float],
    ) -> list[tuple[ToolDefinition, float]]:
        """
        Compute cosine similarity in-process for each tool.

        For each tool:
          1. Check in-process embedding store (populated at registration/startup)
          2. Check EmbeddingCache (Redis / in-memory)
          3. Log warning on miss — embeddings should always be pre-computed

        Cache failures are non-fatal — log and continue with whatever embeddings
        we have. A tool with no embedding gets similarity_score=0.0.
        """
        scored = []

        for tool in tools:
            embedding = await self._get_tool_embedding(tool)
            if embedding is None:
                # No embedding available — assign lowest possible score
                # This tool will only appear if always_include_top pulls it in
                logger.warning(
                    "SemanticRouter: no embedding for tool '%s' (id=%s) — "
                    "run 'ferrata embed' to compute missing embeddings",
                    tool.name, tool.tool_id,
                )
                scored.append((tool, 0.0))
                continue

            score = _cosine_similarity(query_embedding, embedding)
            scored.append((tool, score))

        return scored

    async def _get_tool_embedding(self, tool: ToolDefinition) -> list[float] | None:
        """
        Retrieve a tool's embedding.
        Resolution order:
          1. In-process store (fastest — populated at startup)
          2. EmbeddingCache (Redis / in-memory)
          3. None — no embedding found (should not happen in production)
        """
        # In-process store first
        embedding = self._embeddings.get(tool.tool_id)
        if embedding is not None:
            return embedding

        # Try cache
        try:
            embedding = await self._cache.get(tool.tool_id, tool.version)
            if embedding is not None:
                # Promote to in-process store for subsequent calls this instance lifetime
                self._embeddings[tool.tool_id] = embedding
                return embedding
        except Exception as exc:
            logger.warning(
                "SemanticRouter: cache unavailable for tool '%s': %s — falling through",
                tool.name, exc,
            )

        return None


# ─── Pure functions — no I/O, fully testable ─────────────────────────────────

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Vectors are L2-normalised at storage time (tool registration),
    so dot product == cosine similarity — no need to recompute norms.

    Result is in [-1.0, 1.0]. In practice [0.0, 1.0] for text embeddings.
    """
    if len(a) != len(b):
        raise ValueError(
            f"Embedding dimension mismatch: query has {len(a)} dims, "
            f"tool has {len(b)} dims. "
            f"Check that all tools were embedded with the same model."
        )
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _rank_and_filter(
    scored: list[tuple[ToolDefinition, float]],
    max_tools: int,
    min_similarity: float,
    always_include_top: int,
    top_p: float | None,
) -> list[RankedTool]:
    """
    Apply the full filtering pipeline and return ranked RankedTool list.

    Steps (from spec Section 2.7, step 6):
      1. Sort all tools by score descending
      2. Carve off the safety net (always_include_top) — these always make it
      3. Apply min_similarity filter to the remainder
      4. Optionally apply top_p nucleus selection to the remainder
      5. Combine safety net + filtered remainder
      6. Cap at max_tools (hard ceiling — always applied)
      7. Assign ranks (1-based)

    Pure function — no I/O, no side effects. Directly testable.
    """
    if not scored:
        return []

    # Step 1: Sort descending by score
    sorted_tools = sorted(scored, key=lambda x: x[1], reverse=True)

    # Step 2: Carve off safety net
    safety_net = sorted_tools[:always_include_top]
    remainder = sorted_tools[always_include_top:]

    # Step 3: Apply min_similarity to remainder
    if min_similarity > 0.0:
        remainder = [(t, s) for t, s in remainder if s >= min_similarity]

    # Step 4: Apply top_p nucleus selection to remainder (if configured)
    if top_p is not None and remainder:
        remainder = _nucleus_select(remainder, top_p)

    # Step 5: Combine — safety net first, then filtered remainder
    combined = safety_net + remainder

    # Step 6: Cap at max_tools
    combined = combined[:max_tools]

    # Step 7: Assign 1-based ranks
    return [
        RankedTool(tool=tool, similarity_score=score, rank=i + 1)
        for i, (tool, score) in enumerate(combined)
    ]


def _nucleus_select(
    scored: list[tuple[ToolDefinition, float]],
    top_p: float,
) -> list[tuple[ToolDefinition, float]]:
    """
    Nucleus (top-p) selection: select the smallest set of tools
    whose cumulative normalised score exceeds top_p.

    Normalises scores to sum to 1.0 first (probability distribution).
    Selects fewer tools when routing is confident (one tool dominates),
    more tools when scores are clustered (routing is uncertain).

    Pure function — no I/O.
    """
    total = sum(s for _, s in scored)
    if total == 0.0:
        return scored  # can't normalise — return all

    cumulative = 0.0
    selected = []
    for tool, score in scored:
        normalised = score / total
        cumulative += normalised
        selected.append((tool, score))
        if cumulative >= top_p:
            break

    return selected
