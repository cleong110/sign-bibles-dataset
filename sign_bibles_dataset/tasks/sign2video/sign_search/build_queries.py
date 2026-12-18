"""
Build the sign-search queries and graded relevance judgements (qrels).

Two tasks share the same occurrences (see ``ground_truth.py``):

* ``example`` (search by sign example): the query is one annotated occurrence, cut
  from its video; the system ranks places in the corpus. Every *other* occurrence of
  the same gloss is relevant. Only glosses with at least two occurrences give queries.
  This is "where else did we use this sign?", asked from inside the translation.
* ``gloss`` (search by gloss): the query is the gloss text, for systems with a text
  tower (SignCLIP) or a lexicon. Every occurrence of the gloss is relevant.

Relevance grades (trec_eval gain is the grade):

* 3: same ASL Citizen gloss.
* 2 / 1: a gloss judged to *look like* the query's (``similar`` / ``borderline`` in a
  lookalike review file, e.g. the Similar But Not the Same visual review). A search
  that returns a lookalike made a better mistake than one that returns an unrelated
  sign, and the graded NDCG@10 says so. Without a lookalike file every grade is 3.

Usage:
    python -m sign_bibles_dataset.tasks.sign2video.sign_search.build_queries OUT_DIR \
        [--glosses osb_glosses_v1_4.parquet] [--lookalikes visual_review.csv]

Writes ``occurrences.csv``, ``queries.csv`` and ``qrels.csv`` to OUT_DIR.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from sign_bibles_dataset.tasks.sign2video.sign_search.ground_truth import load_occurrences

logger = logging.getLogger(__name__)

SAME_GLOSS = 3
LOOKALIKE_GRADES: Mapping[str, int] = {"similar": 2, "borderline": 1}
QUERY_COLUMNS = ["query_id", "task", "gloss", "video_id", "start_sec", "end_sec", "occurrence_id"]
QREL_COLUMNS = ["query_id", "occurrence_id", "relevance", "same_video"]

GlossPair = tuple[str, str]


def read_lookalikes(path: str | Path, grades: Mapping[str, int] = LOOKALIKE_GRADES) -> dict[GlossPair, int]:
    """
    Symmetric gloss-pair grades from a review CSV with ``GLOSS_A``, ``GLOSS_B`` and ``verdict``.

    Verdicts not in ``grades`` (``not_similar``, ``variant``) are left out. If a pair
    appears twice, the higher grade wins.
    """
    review = pd.read_csv(path)
    missing = {"GLOSS_A", "GLOSS_B", "verdict"} - set(review.columns)
    if missing:
        raise ValueError(f"{path} lacks column(s) {sorted(missing)}")
    pairs: dict[GlossPair, int] = {}
    for a, b, verdict in review[["GLOSS_A", "GLOSS_B", "verdict"]].itertuples(index=False):
        grade = grades.get(str(verdict).strip())
        if grade is None or a == b:
            continue
        for pair in ((str(a), str(b)), (str(b), str(a))):
            pairs[pair] = max(grade, pairs.get(pair, 0))
    return pairs


def _relevant_occurrences(
    gloss: str, occurrences: pd.DataFrame, lookalikes: Mapping[GlossPair, int]
) -> list[tuple[str, str, int]]:
    """(occurrence_id, video_id, grade) of every occurrence relevant to ``gloss``."""
    grades = {gloss: SAME_GLOSS}
    for (a, b), grade in lookalikes.items():
        if a == gloss:
            grades[b] = max(grade, grades.get(b, 0))
    hits = occurrences[occurrences["gloss"].isin(grades)]
    return [(o, v, grades[g]) for o, v, g in hits[["occurrence_id", "video_id", "gloss"]].itertuples(index=False)]


def build_queries(
    occurrences: pd.DataFrame,
    lookalikes: Mapping[GlossPair, int] | None = None,
    tasks: Sequence[str] = ("example", "gloss"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(queries, qrels)`` for the given tasks; see the module docstring."""
    unknown = set(tasks) - {"example", "gloss"}
    if unknown:
        raise ValueError(f"Unknown task(s): {sorted(unknown)}")
    lookalikes = lookalikes or {}
    counts = occurrences["gloss"].value_counts()
    queries: list[dict[str, object]] = []
    qrels: list[dict[str, object]] = []

    if "example" in tasks:
        repeated = occurrences[occurrences["gloss"].map(counts) >= 2]
        for row in repeated.itertuples(index=False):
            query_id = f"example:{row.occurrence_id}"
            queries.append(
                {"query_id": query_id, "task": "example", "gloss": row.gloss, "video_id": row.video_id,
                 "start_sec": row.start_sec, "end_sec": row.end_sec, "occurrence_id": row.occurrence_id}
            )  # fmt: skip
            for occurrence_id, video_id, grade in _relevant_occurrences(row.gloss, occurrences, lookalikes):
                if occurrence_id != row.occurrence_id:
                    qrels.append(
                        {"query_id": query_id, "occurrence_id": occurrence_id, "relevance": grade,
                         "same_video": video_id == row.video_id}
                    )  # fmt: skip

    if "gloss" in tasks:
        for gloss in sorted(counts.index):
            query_id = f"gloss:{gloss}"
            queries.append({"query_id": query_id, "task": "gloss", "gloss": gloss})
            for occurrence_id, _, grade in _relevant_occurrences(gloss, occurrences, lookalikes):
                qrels.append({"query_id": query_id, "occurrence_id": occurrence_id, "relevance": grade,
                              "same_video": False})  # fmt: skip

    return pd.DataFrame(queries, columns=QUERY_COLUMNS), pd.DataFrame(qrels, columns=QREL_COLUMNS)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build sign-search queries and qrels from the Avodah glosses")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--glosses", help="osb_glosses parquet (path or URL); default: the Hub copy")
    parser.add_argument("--revision", default="main", help="Hub revision of bible-nlp/sign-bibles")
    parser.add_argument("--lookalikes", type=Path, help="Lookalike review CSV (GLOSS_A, GLOSS_B, verdict)")
    parser.add_argument("--tasks", nargs="+", default=["example", "gloss"], choices=["example", "gloss"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    occurrences = load_occurrences(args.glosses, args.revision)
    lookalikes = read_lookalikes(args.lookalikes) if args.lookalikes else {}
    queries, qrels = build_queries(occurrences, lookalikes, args.tasks)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    occurrences.to_csv(args.out_dir / "occurrences.csv", index=False)
    queries.to_csv(args.out_dir / "queries.csv", index=False)
    qrels.to_csv(args.out_dir / "qrels.csv", index=False)
    graded = qrels[qrels["relevance"] < SAME_GLOSS]
    logger.info(
        "%d occurrences of %d glosses in %d videos; %s queries; %d qrels (%d lookalike)",
        len(occurrences), occurrences["gloss"].nunique(), occurrences["video_id"].nunique(),
        queries["task"].value_counts().to_dict(), len(qrels), len(graded),
    )  # fmt: skip


if __name__ == "__main__":
    main()
