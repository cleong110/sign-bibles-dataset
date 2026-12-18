"""Tests for recomputing references and transcripts when converting the published shards."""

import csv
import json
from pathlib import Path

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    BUNDLED_VREF_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_map,
)
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import rederive as rederive_module
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.rederive import (
    BSB_TRANSCRIPT_INFO,
    Rederiver,
    default_rederiver,
    project_slug,
    segments_from_rows,
    video_stem,
)
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.videofolder_incremental import (
    append_changes,
    write_deduplicated_changes,
)

PROJECT = "Chronological Bible Translation in Kenyan Sign Language"
SLUG = "chronological_bible_translation_in_kenyan_sign_language"
SUBSET = "xki"
TOTAL_FRAMES = 1000
VREF_MAP = load_vref_map(str(BUNDLED_VREF_PATH))
VERSES = load_bible_lines(str(BUNDLED_BIBLE_PATH))


def verses(reference: str) -> list[int]:
    return citation_to_text_and_vrefs(reference, VREF_MAP, VERSES)[1]


def key(stem: str) -> str:
    return f"{SUBSET}_{SLUG}_{stem}"


def metadata(bible_ref: str, **extra: object) -> str:
    return json.dumps({"project_name": PROJECT, "total_frames": TOTAL_FRAMES, "bible-ref": bible_ref, **extra})


def transcripts(*segments: tuple[int, int, str, list[int]]) -> str:
    return json.dumps(
        [
            {
                "text": "old",
                "start_frame": start,
                "end_frame": end,
                **BSB_TRANSCRIPT_INFO,
                "biblenlp-vref": vrefs,
                "bible-ref": ref,
            }
            for start, end, ref, vrefs in segments
        ]
    )


def whole_video(reference: str, vrefs: list[int] | None = None) -> str:
    return transcripts((0, TOTAL_FRAMES - 1, reference, verses(reference) if vrefs is None else vrefs))


def write_overrides(directory: Path, rows: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{SLUG}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "bible-ref", "evidence"])
        writer.writerows((video, ref, "test") for video, ref in rows.items())
    return directory


def test_video_stem_and_project_slug():
    assert project_slug("Chronological Bible Stories (CBS) in Nigerian Sign Language") == (
        "chronological_bible_stories_cbs_in_nigerian_sign_language"
    )
    assert video_stem(key("cbs-005-xki-3-passage _ noah"), SUBSET, PROJECT) == "cbs-005-xki-3-passage _ noah"
    with pytest.raises(ValueError, match="does not start with"):
        video_stem("ase_other_project_x", SUBSET, PROJECT)


def test_stale_verse_numbers_are_recomputed():
    """Shards built before the versification fix put English DAN 5:31 on the wrong vref.txt line."""
    stale = [v - 1 for v in verses("DAN 5:31")]
    rederive = Rederiver()
    meta, trans = rederive(key("v"), SUBSET, metadata("DAN 5:31"), whole_video("DAN 5:31", stale))
    (entry,) = json.loads(trans)
    assert entry["biblenlp-vref"] == verses("DAN 5:31") != stale
    assert entry["text"] == citation_to_text_and_vrefs("DAN 5:31", VREF_MAP, VERSES)[0]
    assert (entry["start_frame"], entry["end_frame"]) == (0, TOTAL_FRAMES - 1)
    assert json.loads(meta)["bible-ref"] == "DAN 5:31"
    assert rederive.changes == [
        {"key": key("v"), "old_bible_ref": "DAN 5:31", "new_bible_ref": "DAN 5:31", "old_verses": 1,
         "new_verses": 1, "verses_added": 1, "verses_removed": 1, "old_segments": 1, "new_segments": 1}
    ]  # fmt: skip


def test_up_to_date_sample_is_not_listed_as_changed():
    rederive = Rederiver()
    meta, trans = rederive(key("v"), SUBSET, metadata("GEN 1:1-3"), whole_video("GEN 1:1-3"))
    assert json.loads(trans)[0]["biblenlp-vref"] == verses("GEN 1:1-3")
    assert json.loads(meta)["bible-ref"] == "GEN 1:1-3"
    assert rederive.changes == []


def test_backwards_range_is_repaired_as_prepare_webdataset_does():
    """The Estonian MRK 8:31-1 was published with no transcripts."""
    rederive = Rederiver()
    meta, trans = rederive(key("mrk_8_31-1"), SUBSET, metadata("MRK 8:31-1"), "[]")
    assert json.loads(meta)["bible-ref"] == "MRK 8:31-9:1"
    assert "dbl-bible-ref" not in json.loads(meta)
    assert json.loads(trans)[0]["biblenlp-vref"] == verses("MRK 8:31-9:1")
    assert len(verses("MRK 8:31-9:1")) == 9
    assert rederive.changes[0]["new_verses"] == 9


def test_override_replaces_dbl_reference_and_keeps_it(tmp_path: Path):
    overrides = write_overrides(tmp_path / "overrides", {"cbs-005 noah": "GEN 6:1-22,7:1-24"})
    rederive = Rederiver(overrides_dir=overrides)
    meta, trans = rederive(key("cbs-005 noah"), SUBSET, metadata("GEN 7:1-24"), whole_video("GEN 7:1-24"))
    assert json.loads(meta)["bible-ref"] == "GEN 6:1-22,7:1-24"
    assert json.loads(meta)["dbl-bible-ref"] == "GEN 7:1-24"
    assert json.loads(trans)[0]["biblenlp-vref"] == verses("GEN 6:1-22,7:1-24")


def test_override_fills_a_missing_reference(tmp_path: Path):
    overrides = write_overrides(tmp_path / "overrides", {"fgh-01 creation": "GEN 1:1-31,2:1-3"})
    meta, trans = Rederiver(overrides_dir=overrides)(key("fgh-01 creation"), SUBSET, metadata(""), "[]")
    assert json.loads(meta)["bible-ref"] == "GEN 1:1-31,2:1-3"
    assert "dbl-bible-ref" not in json.loads(meta)
    assert len(json.loads(trans)[0]["biblenlp-vref"]) == 34


def test_stored_verse_segments_are_kept_and_recomputed():
    stored = transcripts((10, 400, "DAN 5:31", [0]), (401, 999, "DAN 6:1-2", [1, 2]))
    meta, trans = Rederiver()(key("asl"), SUBSET, metadata("DAN 5:31,6:1-2"), stored)
    entries = json.loads(trans)
    assert [(e["start_frame"], e["end_frame"], e["bible-ref"]) for e in entries] == [
        (10, 400, "DAN 5:31"),
        (401, 999, "DAN 6:1-2"),
    ]
    assert [e["biblenlp-vref"] for e in entries] == [verses("DAN 5:31"), verses("DAN 6:1-2")]
    assert json.loads(meta)["bible-ref"] == "DAN 5:31,6:1-2"


def test_segment_annotation_wins_and_is_matched_by_project_folder(tmp_path: Path):
    folder = tmp_path / "segments" / SLUG
    folder.mkdir(parents=True)
    (folder / "Cbt-025 Passage.ocr.manualedit.csv").write_text(
        "frame_index,text\n0,Exodus 19:1-4\n300,\n500,Exodus 19:5-6\n", encoding="utf-8"
    )
    (tmp_path / "segments" / "other_project").mkdir()
    (tmp_path / "segments" / "other_project" / "cbt-025 passage.ocr.manualedit.csv").write_text(
        "frame_index,text\n0,Genesis 1:1\n", encoding="utf-8"
    )
    rederive = Rederiver(segments_dir=tmp_path / "segments")
    _, trans = rederive(key("cbt-025 passage"), SUBSET, metadata("EXO 19:1-25"), whole_video("EXO 19:1-25"))
    entries = json.loads(trans)
    assert [(e["start_frame"], e["end_frame"], e["bible-ref"]) for e in entries] == [
        (0, 299, "Exodus 19:1-4"),
        (500, 999, "Exodus 19:5-6"),
    ]
    assert entries[1]["biblenlp-vref"] == verses("EXO 19:5-6")
    assert rederive.changes[0]["new_segments"] == 2


def test_top_level_segment_annotation_is_used_for_any_project(tmp_path: Path):
    (tmp_path / "v.ocr.manualedit.csv").write_text("frame_index,text\n0,GEN 1:1\n", encoding="utf-8")
    _, trans = Rederiver(segments_dir=tmp_path)(key("v"), SUBSET, metadata("GEN 1:1-2"), whole_video("GEN 1:1-2"))
    assert json.loads(trans)[0]["biblenlp-vref"] == verses("GEN 1:1")


def test_segments_from_rows():
    rows = [(0, "GEN 1:1"), (100, ""), (150, "GEN 1:2"), (200, "GEN 1:3")]
    assert segments_from_rows(rows, total_frames=300) == [
        (0, 99, "GEN 1:1"),
        (150, 199, "GEN 1:2"),
        (200, 299, "GEN 1:3"),
    ]


@pytest.mark.parametrize("reference", ["", "ACT 8:37", "Nowhere 3:4"])
def test_reference_without_english_verses_gives_no_transcript(reference: str):
    """ACT 8:37 has no BSB text; an unparsable reference names no verse."""
    meta, trans = Rederiver()(key("v"), SUBSET, metadata(reference), "[]")
    assert json.loads(trans) == []
    assert json.loads(meta)["bible-ref"] == reference


@pytest.mark.parametrize(
    "metadata_json", [None, json.dumps({"total_frames": 10}), json.dumps({"project_name": PROJECT})]
)
def test_sample_without_the_needed_metadata_is_kept_as_is(metadata_json: str | None):
    rederive = Rederiver()
    assert rederive(key("v"), SUBSET, metadata_json, "[]") == (metadata_json, "[]")
    assert rederive.skipped == [key("v")]


def test_changes_are_written_and_appended(tmp_path: Path):
    rederive = Rederiver()
    assert rederive.write_changes(tmp_path) is None
    rederive(key("b"), SUBSET, metadata("MRK 8:31-1"), "[]")
    rederive(key("a"), SUBSET, metadata("DAN 5:31"), whole_video("DAN 5:31", [0]))
    path = rederive.write_changes(tmp_path)
    assert [row["key"] for row in csv.DictReader(path.open(encoding="utf-8"))] == [key("a"), key("b")]

    running = tmp_path / "running.csv"
    append_changes(running, rederive.changes[:1])
    append_changes(running, rederive.changes[1:])
    append_changes(running, [])
    rows = list(csv.DictReader(running.open(encoding="utf-8")))
    assert sorted(row["key"] for row in rows) == [key("a"), key("b")]


def test_default_rederiver_warns_without_data_folders(tmp_path: Path, monkeypatch, caplog):
    monkeypatch.setattr(rederive_module, "DEFAULT_OVERRIDES_DIR", tmp_path / "missing_overrides")
    monkeypatch.setattr(rederive_module, "DEFAULT_SEGMENTS_DIR", tmp_path / "missing_segments")
    with caplog.at_level("WARNING", logger=rederive_module.__name__):
        rederive = default_rederiver()
    assert rederive.overrides_dir is None and rederive.segments_dir is None
    assert "No reference overrides folder" in caplog.text
    assert "No verse-segment annotations folder" in caplog.text


def test_default_rederiver_rejects_a_given_folder_that_is_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="reference overrides"):
        default_rederiver(overrides_dir=tmp_path / "typo")
    with pytest.raises(FileNotFoundError, match="verse-segment annotations"):
        default_rederiver(segments_dir=tmp_path / "typo")


def test_finish_keeps_one_change_row_per_key(tmp_path: Path):
    rederive = Rederiver()
    rederive(key("b"), SUBSET, metadata("MRK 8:31-1"), "[]")
    rederive(key("a"), SUBSET, metadata("DAN 5:31"), whole_video("DAN 5:31", [0]))
    running = tmp_path / "running.csv"
    append_changes(running, rederive.changes)
    append_changes(running, rederive.changes[:1])  # a batch converted again after an interrupted run
    final = tmp_path / "final.csv"
    write_deduplicated_changes(running, final)
    assert [row["key"] for row in csv.DictReader(final.open(encoding="utf-8"))] == [key("a"), key("b")]
