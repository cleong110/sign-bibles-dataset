"""
Add graded relevance to the retrieval tasks' candidate files.

``relevance`` is 2 for the candidate that contains the query verse, 1 for a negative that tells the
same event (an Aland synopsis parallel, in another Gospel) or has nearly the same wording (a verse at
text similarity ``--min-similarity`` or more), and 0 otherwise. ``evaluate.py`` uses it for nDCG@10.
The candidates themselves do not change.

Run ``measure.py`` first; its ``negatives_<model>.parquet`` holds the flags.

Usage: ``python -m sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.grade
--tasks-dir tasks --negatives fn_out/negatives_bge-base-en-v1.5.parquet --output-dir tasks_graded``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.build_tasks import TASKS
from sign_bibles_dataset.tasks.text2video.retrieval.evaluate import RELEVANCE

logger = logging.getLogger(__name__)
CONTAINS_VERSE, PARALLEL, OTHER = 2, 1, 0
# With bge-base-en-v1.5, 7 of 12 hand-checked pairs at 0.85 or more were level 3 (real false negatives)
# and the rest level 2; none below 0.80 was level 3 (REPORT.md). Other models put random pairs elsewhere
# on their scale.
DEFAULT_MIN_SIMILARITY = 0.85


def grade(
    candidates: pd.DataFrame, negatives: pd.DataFrame, min_similarity: float = DEFAULT_MIN_SIMILARITY
) -> pd.Series:
    """The ``relevance`` of each candidate row, from ``measure.py``'s flags for the negatives."""
    flagged = negatives[negatives["aland_vref"].notna() | (negatives["max_sim"] >= min_similarity)]
    parallel = pd.MultiIndex.from_frame(candidates[["query_id", "candidate_id"]]).isin(
        pd.MultiIndex.from_frame(flagged[["query_id", "candidate_id"]])
    )
    relevance = pd.Series(OTHER, index=candidates.index, name=RELEVANCE)
    relevance[parallel] = PARALLEL
    relevance[candidates["relevant"].astype(bool)] = CONTAINS_VERSE
    return relevance


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--tasks-dir", type=Path, required=True, help="build_tasks output directory")
    parser.add_argument("--negatives", type=Path, required=True, help="measure.py's negatives_<model>.parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    negatives = pd.read_parquet(args.negatives, columns=["task", "query_id", "candidate_id", "aland_vref", "max_sim"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        candidates = pd.read_csv(args.tasks_dir / f"{task}_ranking_candidates.csv")
        candidates[RELEVANCE] = grade(candidates, negatives[negatives["task"] == task], args.min_similarity)
        output = args.output_dir / f"{task}_ranking_candidates.csv"
        candidates.to_csv(output, index=False)
        graded = candidates.groupby("query_id")[RELEVANCE].apply(lambda r: (r == PARALLEL).any())
        logger.info("%s task: %d of %d queries have a negative graded %d -> %s",
                    task, graded.sum(), len(graded), PARALLEL, output)  # fmt: skip


if __name__ == "__main__":
    main()
