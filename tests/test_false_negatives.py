import numpy as np
import pandas as pd
import pytest

from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.compare_models import HAND_LABELS, auc
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure import summarise
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import (
    aland_parallel_pairs,
    expand_range,
    load_openbible_cross_references,
    neighbours,
    osis_label,
    read_text_fabric_feature,
)

ORDER = ["GEN 1:1", "GEN 1:2", "GEN 1:3", "JHN 1:1"]
ENGLISH_MAP = {label: i for i, label in enumerate(ORDER)}


def test_osis_label():
    assert osis_label("1Sam.31.4") == "1SA 31:4"
    assert osis_label("John.3.16") == "JHN 3:16"


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("GEN 1:1", "GEN 1:3", ["GEN 1:1", "GEN 1:2", "GEN 1:3"]),
        ("GEN 1:2", "GEN 1:2", ["GEN 1:2"]),
        ("GEN 1:3", "GEN 1:1", ["GEN 1:3"]),  # backwards: the start only
        ("GEN 1:2", "GEN 9:9", ["GEN 1:2"]),  # unknown end
        ("GEN 9:9", "GEN 1:2", []),  # unknown start
    ],
)
def test_expand_range(start, end, expected):
    assert expand_range(start, end, ORDER, ENGLISH_MAP) == expected


def test_cross_references_are_undirected_expanded_and_keep_the_highest_votes(tmp_path):
    path = tmp_path / "cross_references.txt"
    path.write_text(
        "From Verse\tTo Verse\tVotes\t#header\n"
        "Gen.1.1\tGen.1.2-Gen.1.3\t5\n"
        "Gen.1.2\tGen.1.1\t9\n"
        "Gen.1.1\tGen.1.1\t50\n"  # a verse to itself is dropped
        "John.1.1\tGen.1.1\t-3\n"
        "Rev.1.1\tGen.1.1\t7\n",  # not in the map
        encoding="utf-8",
    )
    pairs = load_openbible_cross_references(path, ENGLISH_MAP)
    assert pairs == {frozenset({0, 1}): 9, frozenset({0, 2}): 5, frozenset({3, 0}): -3}


def test_read_text_fabric_feature(tmp_path):
    path = tmp_path / "f.tf"
    path.write_text("@node\n@valueType=str\n\n1\tMatthew\nMatthew\n5-6,8\tMark\nLuke\n", encoding="utf-8")
    assert read_text_fabric_feature(path) == {1: "Matthew", 2: "Matthew", 5: "Mark", 6: "Mark", 8: "Mark", 9: "Luke"}


def test_aland_pairs_only_join_different_gospels():
    books = ["MAT", "MAT", "MRK", "LUK"]
    pairs = aland_parallel_pairs({0: {10}, 1: {10}, 2: {10}, 3: {11}}, books)
    assert pairs == {frozenset({0, 2}), frozenset({1, 2})}
    assert neighbours(pairs) == {0: {2}, 1: {2}, 2: {0, 1}}


def test_summary_counts_queries_with_any_flagged_negative():
    negatives = pd.DataFrame(
        {
            "task": ["video"] * 4,
            "split": ["test", "test", "test", "train"],
            "query_id": ["q1", "q1", "q2", "q3"],
            "aland_vref": [None, "MRK 1:1", None, None],
            "max_sim": [0.9, 0.1, 0.1, 0.82],
            "xref_votes": [None, 3, None, 30],
        }
    )
    table = summarise(negatives).loc["video"]
    assert table.loc["test", "queries"] == 2
    assert table.loc["test", "aland"] == 50
    assert table.loc["test", "sim>=0.85"] == 50
    assert table.loc["train+validation", "sim>=0.80"] == 100
    assert table.loc["train+validation", "xref>=20"] == 100
    assert table.loc["test", "xref>=1"] == 50


def test_auc():
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_hand_labels_ship_with_the_package():
    labels = pd.read_csv(HAND_LABELS)
    assert len(labels) == 48
    assert set(labels["label"]) == {"A", "B", "C", "D"}
