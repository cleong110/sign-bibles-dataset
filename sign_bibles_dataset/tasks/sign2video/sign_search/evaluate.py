"""
Score sign-search runs: ranked lists of places (video, time span) per query.

A run is a CSV with ``query_id``, ``rank`` (0 = best), ``video_id``, ``start_sec`` and
``end_sec``. A system can return any spans, so hits are first matched to annotated
occurrences:

1. Hits on the query's own occurrence (``example`` task) are dropped: finding the
   query clip itself is not a result. A hit is on it when its midpoint is within
   ``tolerance_sec`` of the query's midpoint and nearer to it than to any unclaimed
   relevant occurrence, so a repeat right next to the query can still be found.
2. Going down the ranking, a hit matches the best-graded, then nearest, unclaimed
   relevant occurrence in the same video whose midpoint is within ``tolerance_sec``
   (default 1 s, as in the OSB sign-spotting evaluation) of the hit's midpoint.
   Each occurrence is credited once; a second hit on it counts as a miss.
3. trec_eval (``pytrec_eval``) then scores the matched ranking.

Metrics, one value per query:

* ``NDCG@10``: graded (3 same gloss, 2/1 lookalike; see ``build_queries.py``).
* ``MRR``, ``MAP``, ``P@10``, ``R@10``, ``R@100``: binary, same gloss only.
* ``lookalike@10``: share of the top 10 that landed on a lookalike occurrence.

Results are averaged over queries and, because a few glosses (GOD, ISRAEL, ARMY,
KING) have most of the occurrences, also over glosses (mean of per-gloss means).

``--cross-video`` keeps only relevant occurrences in other videos than the query's,
and drops hits in the query's video: same signer, same story is the easy case.

Usage:
    python -m sign_bibles_dataset.tasks.sign2video.sign_search.evaluate QUERIES_DIR run.csv
    python -m sign_bibles_dataset.tasks.sign2video.sign_search.evaluate QUERIES_DIR \
        --random-baseline videos.csv --output-run random.csv
"""

from __future__ import annotations

import argparse
import logging
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import pytrec_eval

from sign_bibles_dataset.tasks.sign2video.sign_search.build_queries import SAME_GLOSS

logger = logging.getLogger(__name__)

RUN_COLUMNS = ["query_id", "rank", "video_id", "start_sec", "end_sec"]
DEFAULT_TOLERANCE_SEC = 1.0
DEFAULT_DEPTH = 100
TREC_MEASURES = {"ndcg_cut.10", "recip_rank", "map", "P.10", "recall.10,100"}
METRIC_NAMES = {
    "ndcg_cut_10": "NDCG@10",
    "recip_rank": "MRR",
    "map": "MAP",
    "P_10": "P@10",
    "recall_10": "R@10",
    "recall_100": "R@100",
}


def match_hits(
    hits: pd.DataFrame,
    relevant: pd.DataFrame,
    exclude: tuple[str, float] | None = None,
    tolerance_sec: float = DEFAULT_TOLERANCE_SEC,
) -> list[str]:
    """
    Document ids for one query's hits, best first: the matched occurrence id, or ``miss:<rank>``.

    ``hits`` has ``rank``, ``video_id``, ``start_sec``, ``end_sec``; ``relevant`` has
    ``occurrence_id``, ``video_id``, ``midpoint_sec``, ``relevance``. ``exclude`` is the
    query's own (video_id, midpoint_sec); see step 1 of the module docstring.
    """
    claimed: set[str] = set()
    by_video = dict(tuple(relevant.groupby("video_id")))
    docs = []
    for hit in hits.sort_values("rank", kind="stable").itertuples(index=False):
        mid = (hit.start_sec + hit.end_sec) / 2
        candidates = by_video.get(hit.video_id)
        near = None
        if candidates is not None:
            near = candidates[
                ((candidates["midpoint_sec"] - mid).abs() <= tolerance_sec) & ~candidates["occurrence_id"].isin(claimed)
            ]
        if exclude is not None and hit.video_id == exclude[0]:
            own_distance = abs(mid - exclude[1])
            nearest = (near["midpoint_sec"] - mid).abs().min() if near is not None and not near.empty else None
            if own_distance <= tolerance_sec and (nearest is None or own_distance < nearest):
                continue
        match = None
        if near is not None and not near.empty:
            distance = (near["midpoint_sec"] - mid).abs()
            best = near.assign(distance=distance).sort_values(
                ["relevance", "distance"], ascending=[False, True], kind="stable"
            )
            match = str(best["occurrence_id"].iloc[0])
        if match is None:
            docs.append(f"miss:{hit.rank}")
        else:
            claimed.add(match)
            docs.append(match)
    return docs


def _trec_scores(rankings: Mapping[str, list[str]], qrels: Mapping[str, Mapping[str, int]]) -> dict[str, dict]:
    run = {q: {doc: float(len(docs) - i) for i, doc in enumerate(docs)} for q, docs in rankings.items() if docs}
    return pytrec_eval.RelevanceEvaluator(qrels, TREC_MEASURES).evaluate(run)


def evaluate_run(
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
    occurrences: pd.DataFrame,
    run: pd.DataFrame,
    tolerance_sec: float = DEFAULT_TOLERANCE_SEC,
    cross_video: bool = False,
) -> pd.DataFrame:
    """Per-query metrics (one row per query that has at least one relevant occurrence)."""
    missing = [column for column in RUN_COLUMNS if column not in run.columns]
    if missing:
        raise ValueError(f"Run is missing column(s): {', '.join(missing)}")
    mids = occurrences.set_index("occurrence_id")
    mids = (mids["start_sec"] + mids["end_sec"]) / 2
    judged = qrels.merge(occurrences[["occurrence_id", "video_id"]], on="occurrence_id", how="left")
    if judged["video_id"].isna().any():
        raise ValueError("qrels name occurrences that are not in occurrences.csv")
    judged["midpoint_sec"] = judged["occurrence_id"].map(mids)
    if cross_video:
        judged = judged[~judged["same_video"]]
    run_by_query = dict(tuple(run.groupby("query_id")))
    judged_by_query = dict(tuple(judged.groupby("query_id")))

    rankings: dict[str, list[str]] = {}
    graded: dict[str, dict[str, int]] = {}
    binary: dict[str, dict[str, int]] = {}
    lookalike_share: dict[str, float] = {}
    rows = []
    for query in queries.itertuples(index=False):
        relevant = judged_by_query.get(query.query_id)
        if relevant is None or not (relevant["relevance"] == SAME_GLOSS).any():
            continue
        hits = run_by_query.get(query.query_id, pd.DataFrame(columns=RUN_COLUMNS))
        own = None
        if isinstance(query.occurrence_id, str) and query.occurrence_id:
            own = (query.video_id, float(mids[query.occurrence_id]))
            if cross_video:
                hits = hits[hits["video_id"] != query.video_id]
        docs = match_hits(hits, relevant, own, tolerance_sec)
        grades = dict(zip(relevant["occurrence_id"], relevant["relevance"].astype(int), strict=True))
        rankings[query.query_id] = docs
        graded[query.query_id] = grades
        binary[query.query_id] = {o: 1 for o, g in grades.items() if g == SAME_GLOSS}
        top = docs[:10]
        lookalike_share[query.query_id] = sum(0 < grades.get(d, 0) < SAME_GLOSS for d in top) / 10
        rows.append({"query_id": query.query_id, "task": query.task, "gloss": query.gloss,
                     "relevant": len(binary[query.query_id]), "answered": bool(docs)})  # fmt: skip

    ndcg = _trec_scores(rankings, graded)
    flat = _trec_scores(rankings, binary)
    per_query = pd.DataFrame(rows)
    if per_query.empty:
        raise ValueError("No query has a relevant occurrence")
    for measure, name in METRIC_NAMES.items():
        source = ndcg if measure == "ndcg_cut_10" else flat
        per_query[name] = [source.get(q, {}).get(measure, 0.0) for q in per_query["query_id"]]
    per_query["lookalike@10"] = per_query["query_id"].map(lookalike_share)
    unanswered = int((~per_query["answered"]).sum())
    if unanswered:
        logger.warning("%d queries have no hits and score 0", unanswered)
    return per_query


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per task, averaged over queries and over glosses."""
    metrics = [*METRIC_NAMES.values(), "lookalike@10"]
    rows = []
    for task, group in per_query.groupby("task", sort=True):
        by_query = group[metrics].mean()
        by_gloss = group.groupby("gloss")[metrics].mean().mean()
        rows.append({"task": task, "average": "queries", "queries": len(group), "glosses": group["gloss"].nunique(),
                     **by_query.to_dict()})  # fmt: skip
        rows.append({"task": task, "average": "glosses", "queries": len(group), "glosses": group["gloss"].nunique(),
                     **by_gloss.to_dict()})  # fmt: skip
    return pd.DataFrame(rows)


def random_run(
    queries: pd.DataFrame,
    videos: pd.DataFrame,
    depth: int = DEFAULT_DEPTH,
    window_sec: float = 0.65,
    seed: int = 0,
) -> pd.DataFrame:
    """Hits at uniformly random times, videos weighted by duration (``video_id``, ``duration_sec``)."""
    rng = random.Random(seed)
    ids = list(videos["video_id"])
    weights = list(videos["duration_sec"].astype(float))
    rows = []
    for query_id in queries["query_id"]:
        for rank, video_id in enumerate(rng.choices(ids, weights=weights, k=depth)):
            duration = float(videos.loc[videos["video_id"] == video_id, "duration_sec"].iloc[0])
            start = rng.uniform(0.0, max(duration - window_sec, 0.0))
            rows.append({"query_id": query_id, "rank": rank, "video_id": video_id,
                         "start_sec": start, "end_sec": start + window_sec})  # fmt: skip
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a sign-search run")
    parser.add_argument("queries_dir", type=Path, help="Folder with occurrences.csv, queries.csv, qrels.csv")
    parser.add_argument("run_csv", type=Path, nargs="?")
    parser.add_argument("--random-baseline", type=Path, metavar="VIDEOS_CSV", help="video_id,duration_sec")
    parser.add_argument("--output-run", type=Path, help="Where to save the random run")
    parser.add_argument("--tolerance-sec", type=float, default=DEFAULT_TOLERANCE_SEC)
    parser.add_argument("--cross-video", action="store_true", help="Only count relevant signs in other videos")
    parser.add_argument("--per-query-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    queries = pd.read_csv(args.queries_dir / "queries.csv")
    qrels = pd.read_csv(args.queries_dir / "qrels.csv")
    occurrences = pd.read_csv(args.queries_dir / "occurrences.csv")
    if args.random_baseline:
        run = random_run(queries, pd.read_csv(args.random_baseline), seed=args.seed)
        if args.output_run:
            run.to_csv(args.output_run, index=False)
    elif args.run_csv:
        run = pd.read_csv(args.run_csv)
    else:
        parser.error("give run_csv or --random-baseline")

    per_query = evaluate_run(queries, qrels, occurrences, run, args.tolerance_sec, args.cross_video)
    results = summarize(per_query)
    logger.info("Results:\n%s", results.to_string(index=False, float_format="%.3f"))
    if args.per_query_csv:
        per_query.to_csv(args.per_query_csv, index=False)
    if args.output_csv:
        results.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
