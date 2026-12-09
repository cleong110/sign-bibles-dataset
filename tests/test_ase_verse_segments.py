"""Tests for the ASL verse-segment annotation files and their checks."""

import csv
from pathlib import Path

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    load_bible_lines,
    load_vref_map,
)
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.ase_verse_segments import (
    ANNOTATIONS_DIR,
    annotation_files,
    install,
    problems,
)


@pytest.fixture(scope="module")
def lookup():
    return load_vref_map(str(BUNDLED_BIBLE_PATH.parent / "vref.txt")), load_bible_lines(str(BUNDLED_BIBLE_PATH))


def write(path: Path, rows: list[tuple[int, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame_index", "text"])
        writer.writerows(rows)
    return path


def test_bundled_annotations_exist():
    assert len(annotation_files()) == 136


@pytest.mark.parametrize("path", annotation_files(), ids=lambda p: p.name[:30])
def test_bundled_annotation_has_no_problems(path, lookup):
    assert problems(path, *lookup) == []


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([(40, "Genesis 3:4-5"), (1140, "Genesis 3:4-5")], "repeats"),
        ([(40, "Luke 5,4-5")], "comma before the chapter"),
        ([(40, "Genesis 1:1"), (30, "Genesis 1:2")], "does not come after"),
        ([(40, "Nobook 1:1")], "Found no vrefs"),
    ],
)
def test_problems_found(tmp_path, lookup, rows, expected):
    found = problems(write(tmp_path / "x.ocr.manualedit.csv", rows), *lookup)
    assert any(expected in p for p in found), found


def test_gap_rows_are_fine(tmp_path, lookup):
    rows = [(40, "Exodus 19:1-4"), (2990, ""), (4290, "Exodus 19:7-8"), (12550, "")]
    assert problems(write(tmp_path / "x.ocr.manualedit.csv", rows), *lookup) == []


def test_install_matches_lowercased_stem(tmp_path):
    root = tmp_path / "annotations" / "some_project"
    root.mkdir(parents=True)
    write(root / "cbt-001-ase-3-passage _ god creates the world.ocr.manualedit.csv", [(30, "Genesis 1:1-5")])
    videos = tmp_path / "videos" / "Some Project"
    videos.mkdir(parents=True)
    (videos / "CBT-001-ase-3-Passage _ God Creates the World.mp4").write_bytes(b"")
    written = install(tmp_path / "videos", root=tmp_path / "annotations")
    assert [p.name for p in written] == ["CBT-001-ase-3-Passage _ God Creates the World.ocr.manualedit.csv"]
    assert written[0].read_text(encoding="utf-8").startswith("frame_index,text")


def test_annotations_dir_is_in_repo():
    assert ANNOTATIONS_DIR.name == "ase_verse_segments"
    assert ANNOTATIONS_DIR.parent.name == "data"


def test_install_picks_the_project_folder_when_names_clash(tmp_path):
    annotations = tmp_path / "annotations"
    for project in ("cbt_asl_passages", "cbt_asl_passages_expanded"):
        (annotations / project).mkdir(parents=True)
        write(annotations / project / "cbt-002-ase-3-passage.ocr.manualedit.csv", [(40, f"Genesis 2:{len(project)}")])
        (tmp_path / "videos" / project.replace("_", " ").title()).mkdir(parents=True)
        (tmp_path / "videos" / project.replace("_", " ").title() / "CBT-002-ase-3-Passage.mp4").write_bytes(b"")
    written = install(tmp_path / "videos", root=annotations)
    assert len(written) == 2
    for target in written:
        expanded = "Expanded" in target.parent.name
        assert target.read_text(encoding="utf-8").splitlines()[1] == f"40,Genesis 2:{25 if expanded else 16}"
