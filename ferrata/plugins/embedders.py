"""
ferrata/plugins/embedders.py

Ferrata — Built-in EmbeddingBackend implementations.

LocalEmbedder:
    Uses sentence-transformers (HuggingFace) to compute embeddings locally.
    No API key. No cost per call. Runs on CPU — no GPU required.
    Requires: pip install sentence-transformers

    Default model: all-MiniLM-L6-v2
      - 90MB download on first use, cached locally after that
      - 384-dimensional vectors
      - Fast on CPU (~5ms per embed on modern hardware)
      - Good quality for tool selection tasks

    Other good models for tool selection:
      - all-mpnet-base-v2     (768 dims, higher quality, slower)
      - all-MiniLM-L12-v2    (384 dims, slightly better than L6)
      - paraphrase-MiniLM-L6-v2 (384 dims, good for short phrases)
"""

from __future__ import annotations

import asyncio
import logging
from functools import cached_property
from typing import Any

from ferrata.plugins.interfaces import EmbeddingBackend

logger = logging.getLogger(__name__)


class LocalEmbedder(EmbeddingBackend):
    """
    EmbeddingBackend using sentence-transformers.
    Runs locally — no API key, no network calls after first model download.

    Usage:
        gateway = ToolGateway(
            repository=repo,
            embedding_backend=LocalEmbedder(),
        )

    Custom model:
        embedding_backend=LocalEmbedder(model="all-mpnet-base-v2")

    The model is downloaded from HuggingFace Hub on first use (~90MB for
    the default model) and cached in ~/.cache/huggingface/. Subsequent
    starts load from cache — no network required.
    """

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        """
        model: HuggingFace model name or local path.
               Default "all-MiniLM-L6-v2" — fast, small, good quality.
        """
        self._model_name = model
        self._model: Any = None  # loaded lazily on first embed() call

    def _load(self) -> Any:
        """Load the model — called once on first use."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "LocalEmbedder requires the sentence-transformers library.\n"
                "Install it with:\n"
                "    pip install sentence-transformers\n"
                "This will also install PyTorch (~800MB). "
                "For API-based embeddings without this dependency, "
                "use OpenAIEmbedder instead."
            )

        logger.info(
            "LocalEmbedder: loading model '%s' "
            "(downloads ~90MB on first use, cached after that)",
            self._model_name,
        )
        self._model = SentenceTransformer(self._model_name)
        logger.info("LocalEmbedder: model '%s' ready.", self._model_name)
        return self._model

    async def embed(self, text: str) -> list[float]:
        """
        Compute embedding for text.

        sentence-transformers is synchronous — we run it in a thread
        pool to avoid blocking the event loop.
        """
        loop = asyncio.get_event_loop()
        model = self._load()
        vector = await loop.run_in_executor(
            None,
            lambda: model.encode(text, normalize_embeddings=True).tolist(),
        )
        return vector

    @property
    def model_id(self) -> str:
        return self._model_name
