"""Tests for the sign-search ground truth, queries, qrels and evaluator (tasks/sign2video/sign_search)."""

import pandas as pd
import pytest

from sign_bibles_dataset.tasks.sign2video.sign_search.build_queries import (
    SAME_GLOSS,
    build_queries,
    read_lookalikes,
)
from sign_bibles_dataset.tasks.sign2video.sign_search.evaluate import (
    evaluate_run,
    match_hits,
    random_run,
    summarize,
)
from sign_bibles_dataset.tasks.sign2video.sign_search.ground_truth import (
    VIDEO_ID_PREFIX,
    occurrences_from_glosses,
)

FILE_A = "CBT-001-ase-3-Passage _ God Creates the World"
FILE_B = "CBT-104-ase-3-Passage _ Paul Travels to Corinth"
VIDEO_A = VIDEO_ID_PREFIX + FILE_A.lower()
VIDEO_B = VIDEO_ID_PREFIX + FILE_B.lower()


def raw_row(file: str, sign: str, gloss: str | None, start: float, end: float) -> dict:
    return {"Sign": sign, "ASL Citizen Gloss": gloss, "file": file, "Begin Time - ss.msec": start,
            "End Time - ss.msec": end}  # fmt: skip


@pytest.fixture
def occurrences() -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            raw_row(FILE_B, "WORK", "WORK", 48.5, 48.9),
            raw_row(FILE_A, "GOD", "GOD", 10.0, 10.5),
            raw_row(FILE_A, "GOD", "GOD", 30.0, 30.4),
            raw_row(FILE_A, "(in vain)", None, 35.0, 36.0),
            raw_row(FILE_A, "LIGHT", "LIGHT", 40.0, 40.6),
            raw_row(FILE_B, "GOD", "GOD", 5.0, 5.6),
            raw_row(FILE_B, "WORK WORK WORK", " WORK ", 60.0, 61.3),
            raw_row(FILE_B, "TRADITION", "TRADITION", 70.0, 70.5),
        ]
    )
    return occurrences_from_glosses(raw)


def test_occurrences_drop_missing_glosses_and_number_in_time_order(occurrences: pd.DataFrame) -> None:
    assert len(occurrences) == 7
    assert "(in vain)" not in set(occurrences["annotation"])
    a = occurrences[occurrences["video_id"] == VIDEO_A]
    assert a["occurrence_id"].tolist() == ["cbt-001#000", "cbt-001#001", "cbt-001#002"]
    assert a["gloss"].tolist() == ["GOD", "GOD", "LIGHT"]
    assert set(occurrences["gloss"]) == {"GOD", "LIGHT", "WORK", "TRADITION"}  # " WORK " stripped


def test_example_queries_exclude_self_and_need_two_occurrences(occurrences: pd.DataFrame) -> None:
    queries, qrels = build_queries(occurrences, tasks=["example"])
    assert set(queries["gloss"]) == {"GOD", "WORK"}  # LIGHT and TRADITION occur once
    first_god = "example:cbt-001#000"
    judged = qrels[qrels["query_id"] == first_god].set_index("occurrence_id")
    assert set(judged.index) == {"cbt-001#001", "cbt-104#000"}
    assert judged.loc["cbt-001#001", "same_video"] and not judged.loc["cbt-104#000", "same_video"]
    assert (qrels["relevance"] == SAME_GLOSS).all()


def test_gloss_queries_and_lookalike_grades(occurrences: pd.DataFrame, tmp_path) -> None:
    review = tmp_path / "review.csv"
    pd.DataFrame(
        {"GLOSS_A": ["TRADITION", "GOD", "LIGHT"], "GLOSS_B": ["WORK", "LIGHT", "GOD"],
         "verdict": ["similar", "borderline", "not_similar"]}
    ).to_csv(review, index=False)  # fmt: skip
    lookalikes = read_lookalikes(review)
    assert lookalikes == {("TRADITION", "WORK"): 2, ("WORK", "TRADITION"): 2, ("GOD", "LIGHT"): 1, ("LIGHT", "GOD"): 1}
    _, qrels = build_queries(occurrences, lookalikes, tasks=["gloss"])
    work = qrels[qrels["query_id"] == "gloss:WORK"].set_index("occurrence_id")["relevance"].to_dict()
    assert work == {"cbt-104#001": 3, "cbt-104#002": 3, "cbt-104#003": 2}


def test_unknown_task_is_rejected(occurrences: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        build_queries(occurrences, tasks=["sign-spotting"])


def hit(rank: int, video: str, mid: float, width: float = 0.6) -> dict:
    return {"rank": rank, "video_id": video, "start_sec": mid - width / 2, "end_sec": mid + width / 2}


def test_match_hits_drops_self_credits_once_and_prefers_grade() -> None:
    relevant = pd.DataFrame(
        {"occurrence_id": ["o1", "o2", "o3"], "video_id": ["v", "v", "w"],
         "midpoint_sec": [10.0, 10.8, 5.0], "relevance": [3, 2, 3]}
    )  # fmt: skip
    hits = pd.DataFrame([hit(0, "v", 20.25), hit(1, "v", 10.6), hit(2, "v", 10.5), hit(3, "w", 5.4), hit(4, "w", 5.2)])
    docs = match_hits(hits, relevant, exclude=("v", 20.0))
    # rank 0 is the query itself; rank 1 takes the grade-3 o1 over the nearer grade-2 o2;
    # rank 2 takes o2; rank 4 is a second hit on o3.
    assert docs == ["o1", "o2", "o3", "miss:4"]


def test_match_hits_keeps_a_repeat_next_to_the_query() -> None:
    relevant = pd.DataFrame({"occurrence_id": ["rep"], "video_id": ["v"], "midpoint_sec": [10.9], "relevance": [3]})
    docs = match_hits(pd.DataFrame([hit(0, "v", 10.8)]), relevant, exclude=("v", 10.0))
    assert docs == ["rep"]


def test_perfect_and_empty_runs(occurrences: pd.DataFrame) -> None:
    queries, qrels = build_queries(occurrences)
    mids = occurrences.set_index("occurrence_id")
    rows = []
    for query_id, group in qrels.groupby("query_id"):
        for rank, occurrence_id in enumerate(group["occurrence_id"]):
            occ = mids.loc[occurrence_id]
            rows.append({"query_id": query_id, "rank": rank, "video_id": occ["video_id"],
                         "start_sec": occ["start_sec"], "end_sec": occ["end_sec"]})  # fmt: skip
    perfect = evaluate_run(queries, qrels, occurrences, pd.DataFrame(rows))
    assert perfect["MRR"].eq(1).all() and perfect["NDCG@10"].eq(1).all() and perfect["R@100"].eq(1).all()

    empty = evaluate_run(queries, qrels, occurrences, pd.DataFrame(columns=list(rows[0])))
    assert empty["NDCG@10"].eq(0).all() and not empty["answered"].any()

    summary = summarize(perfect)
    assert set(summary["task"]) == {"example", "gloss"} and set(summary["average"]) == {"queries", "glosses"}


def test_cross_video_drops_same_video_judgements(occurrences: pd.DataFrame) -> None:
    queries, qrels = build_queries(occurrences, tasks=["example"])
    run = pd.DataFrame(columns=["query_id", "rank", "video_id", "start_sec", "end_sec"])
    within = evaluate_run(queries, qrels, occurrences, run)
    across = evaluate_run(queries, qrels, occurrences, run, cross_video=True)
    assert len(within) == 5  # 3 GOD + 2 WORK
    assert len(across) == 3  # WORK's occurrences are all in one video


def test_random_run_shape(occurrences: pd.DataFrame) -> None:
    queries, _ = build_queries(occurrences)
    videos = pd.DataFrame({"video_id": [VIDEO_A, VIDEO_B], "duration_sec": [100.0, 50.0]})
    run = random_run(queries, videos, depth=7)
    assert len(run) == 7 * len(queries)
    assert run["end_sec"].le(100.0).all() and run["start_sec"].ge(0).all()
