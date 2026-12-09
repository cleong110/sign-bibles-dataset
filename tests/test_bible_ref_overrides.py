"""Tests for the bible-ref override files and their loader."""

import csv
from pathlib import Path

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.bible_ref_overrides import (
    COLUMNS,
    OVERRIDES_DIR,
    check,
    override_for,
    project_slug,
    read_overrides,
)

SSSL = "Chronological Bible Translation in South Sudanese Sign Language"


def write(path: Path, rows: list[tuple[str, str, str]], columns: list[str] = COLUMNS) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def test_project_slug_matches_webdataset_keys():
    assert project_slug(SSSL) == "chronological_bible_translation_in_south_sudanese_sign_language"
    assert (
        project_slug("Chronological Bible Translation in American Sign Language (119 Introductions and Passages)")
        == "chronological_bible_translation_in_american_sign_language_119_introductions_and_passages"
    )


def test_override_for_matches_lowercased_stem(tmp_path):
    write(tmp_path / f"{project_slug(SSSL)}.csv", [("fgh-01-sssl-1-topic _ the creation", "GEN 1:1-31", "test")])
    video = Path("/videos/FGH-01-SSSL-1-Topic _ The Creation.mp4")
    assert override_for(SSSL, video, root=tmp_path) == "GEN 1:1-31"
    assert override_for(SSSL, Path("/videos/other.mp4"), root=tmp_path) == ""
    assert override_for("Some Other Project", video, root=tmp_path) == ""


def test_repeated_video_is_rejected(tmp_path):
    path = write(tmp_path / "p.csv", [("a", "GEN 1:1", ""), ("a", "GEN 1:2", "")])
    with pytest.raises(ValueError, match="twice"):
        read_overrides(path)


def test_wrong_columns_are_rejected(tmp_path):
    path = write(tmp_path / "p.csv", [("a", "GEN 1:1")], columns=["video", "ref"])
    with pytest.raises(ValueError, match="columns"):
        read_overrides(path)


def test_check_reports_unresolvable_reference(tmp_path):
    write(tmp_path / "p.csv", [("a", "GEN 1:1", ""), ("b", "GEN 99:1", ""), ("c", "", "")])
    assert check(tmp_path) == 2


def test_bundled_overrides_resolve():
    assert check() == 0


def test_bundled_south_sudanese_overrides():
    refs = read_overrides(OVERRIDES_DIR / f"{project_slug(SSSL)}.csv")
    assert len(refs) == 481
    assert all(video.split("-", 1)[0] in {"fgh", "sgh"} for video in refs)
