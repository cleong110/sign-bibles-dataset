"""Sentence embeddings of verse text (bundled BSB), cached per model."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import get_bible_verse_by_vref_index

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"


def model_tag(model: str) -> str:
    """``"BAAI/bge-base-en-v1.5"`` -> ``"bge-base-en-v1.5"``, for file names."""
    return model.rsplit("/", 1)[-1]


def embed_verses(
    vrefs: Iterable[int], model: str, cache_dir: Path, threads: int | None = None
) -> dict[int, np.ndarray]:
    """
    Unit-length embeddings of the verses (``vref.txt`` lines) that have text, keyed by line.

    Kept in ``cache_dir/emb_<model>.npz`` and reused when it covers every verse asked for.
    """
    from fastembed import TextEmbedding  # in the "false-negatives" extra

    wanted = sorted(v for v in set(vrefs) if get_bible_verse_by_vref_index(v))
    cache = cache_dir / f"emb_{model_tag(model)}.npz"
    if cache.exists():
        data = np.load(cache)
        if set(data["vrefs"].tolist()) >= set(wanted):
            return dict(zip(data["vrefs"].tolist(), data["emb"], strict=True))
    logger.info("Embedding %d verses with %s", len(wanted), model)
    encoder = TextEmbedding(model_name=model, threads=threads)
    vectors = np.array(list(encoder.embed([get_bible_verse_by_vref_index(v) for v in wanted], batch_size=64)))
    vectors = vectors.astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-9)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vrefs=np.array(wanted), emb=vectors)
    return dict(zip(wanted, vectors, strict=True))


def load_embeddings(model: str, cache_dir: Path) -> dict[int, np.ndarray]:
    """Embeddings that ``embed_verses`` cached for ``model``."""
    data = np.load(cache_dir / f"emb_{model_tag(model)}.npz")
    return dict(zip(data["vrefs"].tolist(), data["emb"], strict=True))
