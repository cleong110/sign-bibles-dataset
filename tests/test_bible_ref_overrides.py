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
    resolve_bible_ref,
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
    assert len(refs) == 491
    assert all(video.split("-", 1)[0] in {"fgh", "sgh", "kgh"} for video in refs)


def test_resolve_bible_ref_prefers_override_and_keeps_dbl(tmp_path):
    write(tmp_path / f"{project_slug(SSSL)}.csv", [("a", "GEN 6:1-22,7:1-24", "test"), ("b", "GEN 1:1", "test")])
    assert resolve_bible_ref("GEN 7:1-24", SSSL, Path("/v/A.mp4"), root=tmp_path) == ("GEN 6:1-22,7:1-24", "GEN 7:1-24")
    assert resolve_bible_ref("", SSSL, Path("/v/a.mp4"), root=tmp_path) == ("GEN 6:1-22,7:1-24", "")
    assert resolve_bible_ref("GEN 1:1", SSSL, Path("/v/b.mp4"), root=tmp_path) == ("GEN 1:1", "")
    assert resolve_bible_ref("GEN 2:1", SSSL, Path("/v/none.mp4"), root=tmp_path) == ("GEN 2:1", "")


CBS_CORRECTIONS = {"cbs-005-": "GEN 6:1-22,7:1-24,8:1-22,9:1-17", "cbs-007-": "GEN 12:1-20,13:1-18"}


def test_bundled_cbs_story_corrections():
    """Stories 5 (Noah) and 7 (Abram): five parts each, in all 11 CBS projects."""
    files = [p for p in OVERRIDES_DIR.glob("*.csv") if "south_sudanese" not in p.name]
    assert len(files) == 11
    for path in files:
        refs = {video: r for video, r in read_overrides(path).items() if video.startswith("cbs-")}
        assert len(refs) == 5 * len(CBS_CORRECTIONS), path.name
        for prefix, ref in CBS_CORRECTIONS.items():
            story = {video: r for video, r in refs.items() if video.startswith(prefix)}
            assert len(story) == 5, (path.name, prefix)
            assert set(story.values()) == {ref}, (path.name, prefix)


def test_bundled_south_sudanese_story_7_follows_card():
    refs = read_overrides(OVERRIDES_DIR / f"{project_slug(SSSL)}.csv")
    story = {video: ref for video, ref in refs.items() if video.startswith("fgh-07-")}
    assert len(story) == 4
    assert set(story.values()) == {CBS_CORRECTIONS["cbs-007-"]}


def test_bundled_kgh_copies_of_story_7():
    """The kgh series repeats CBS story 7 (Kenyan kgh-006, South Sudanese kgh-06): five parts each."""
    for slug, prefix in [
        ("chronological_bible_translation_in_kenyan_sign_language", "kgh-006-"),
        (project_slug(SSSL), "kgh-06-"),
    ]:
        refs = read_overrides(OVERRIDES_DIR / f"{slug}.csv")
        story = {video: ref for video, ref in refs.items() if video.startswith(prefix)}
        assert len(story) == 5, slug
        assert set(story.values()) == {CBS_CORRECTIONS["cbs-007-"]}, slug


def test_bundled_kenyan_kgh_005_is_noah():
    """Kenyan kgh-005 copies cbs-005 (Noah) but DBL gives it the Babel reference."""
    refs = read_overrides(OVERRIDES_DIR / "chronological_bible_translation_in_kenyan_sign_language.csv")
    story = {video: ref for video, ref in refs.items() if video.startswith("kgh-005-")}
    assert len(story) == 5
    assert set(story.values()) == {CBS_CORRECTIONS["cbs-005-"]}


def test_bundled_south_sudanese_crucifixion_adds_card_verses():
    refs = read_overrides(OVERRIDES_DIR / f"{project_slug(SSSL)}.csv")
    story = {video: ref for video, ref in refs.items() if video.startswith("kgh-28-")}
    assert len(story) == 5
    assert set(story.values()) == {"MAT 27:31-56,27:60-66;LUK 23:34,23:39-43;JHN 19:31-42"}
