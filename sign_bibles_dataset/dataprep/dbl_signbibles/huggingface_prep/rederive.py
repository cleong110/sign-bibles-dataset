"""
Recompute a sample's Bible reference, verse numbers and English transcripts with the current code.

The published WebDataset shards store each sample's ``bible-ref`` (in ``<key>.json``) and its
transcripts (``<key>.transcripts.json``: English verse text plus ``biblenlp-vref`` line numbers of
``vref.txt``) as they were computed when the shards were built. Fixes made since then, such as the
versification mapping, the repair of backwards ranges like ``MRK 8:31-1`` and corrected references,
change those fields but not the videos or poses. ``Rederiver`` recomputes the fields from the stored
reference strings, so a conversion of the old shards (``webdataset_to_videofolder``) gives the same
references and transcripts that ``prepare_webdataset`` would give today, without recomputing poses.

For each sample:

- **Reference.** DBL's reference as stored, with a backwards range repaired as ``prepare_webdataset``
  does. A row in ``--bible-ref-overrides`` replaces it, and DBL's is then kept in ``dbl-bible-ref``.
- **Transcripts.** From a ``<video>.ocr.manualedit.csv`` in ``--segment-annotations`` if there is one
  (the hand-made ASL verse segments). Otherwise a sample whose stored transcripts are verse segments
  keeps its segments and their references, with text and verse numbers recomputed. Otherwise one
  transcript spans the whole video and uses the sample's reference.

The overrides folder has one ``<project slug>.csv`` per project with columns ``video,bible-ref,evidence``,
and the segments folder has ``<video>.ocr.manualedit.csv`` files with ``frame_index,text`` rows, in a
folder named for the project slug (or at the top level), the formats of ``data/bible_ref_overrides`` and
``data/ase_verse_segments``.
"""

import csv
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    BUNDLED_VREF_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_map,
    repair_backwards_verse_range,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OVERRIDES_DIR = REPO_ROOT / "data" / "bible_ref_overrides"
DEFAULT_SEGMENTS_DIR = REPO_ROOT / "data" / "ase_verse_segments"
SEGMENTS_SUFFIX = ".ocr.manualedit.csv"
OVERRIDE_COLUMNS = ["video", "bible-ref", "evidence"]
VREF_KEY = "biblenlp-vref"

# What prepare_webdataset writes for the eng-engbsb eBible translation, the only one the dataset uses.
BSB_TRANSCRIPT_INFO: dict[str, Any] = {
    "language": {"name": "English", "ISO639-3": "eng", "BCP-47": "en"},
    "license": "public domain",
    "source": "http://ebible.org/engbsb/",
}


def project_slug(project_name: str) -> str:
    """The project's name as ``WebDatasetCreator`` writes it in sample keys."""
    text = re.sub(r"[^\w\s-]", "", project_name.lower())
    return re.sub(r"[\s_-]+", "_", text).strip("_")


def video_stem(key: str, subset: str, project_name: str) -> str:
    """The lowercased video file stem in a sample key ``<subset>_<project slug>_<stem>``."""
    prefix = f"{subset}_{project_slug(project_name)}_"
    if not key.startswith(prefix):
        raise ValueError(f"Key {key!r} does not start with {prefix!r}")
    return key[len(prefix) :]


def read_overrides(path: Path) -> dict[str, str]:
    """Video stem -> reference for one project's override file."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != OVERRIDE_COLUMNS:
            raise ValueError(f"{path.name}: columns {reader.fieldnames}, expected {OVERRIDE_COLUMNS}")
        refs: dict[str, str] = {}
        for row in reader:
            video = row["video"].strip()
            if video in refs:
                raise ValueError(f"{path.name}: {video!r} appears twice")
            refs[video] = row["bible-ref"].strip()
    return refs


def read_segment_rows(path: Path) -> list[tuple[int, str]]:
    """``(frame_index, text)`` rows of a verse-segment annotation, in file order."""
    with path.open(newline="", encoding="utf-8") as f:
        return [(int(row["frame_index"]), (row["text"] or "").strip()) for row in csv.DictReader(f)]


def segments_from_rows(rows: Sequence[tuple[int, str]], total_frames: int) -> list[tuple[int, int, str]]:
    """
    ``(start_frame, end_frame, reference)`` segments, as ``prepare_webdataset.build_transcripts`` reads them.

    A segment runs from its row's frame to the frame before the next row, the last one to the end of the
    video. A row with empty text starts a stretch that belongs to no segment.
    """
    segments = []
    for index, (start, text) in enumerate(rows):
        end = rows[index + 1][0] - 1 if index + 1 < len(rows) else total_frames - 1
        if text:
            segments.append((start, end, text))
    return segments


def is_whole_video(transcripts: list[dict[str, Any]], bible_ref: str, total_frames: int) -> bool:
    """Whether stored transcripts are the single whole-video fallback rather than verse segments."""
    if len(transcripts) > 1:
        return False
    return all(
        (t.get("start_frame"), t.get("end_frame"), t.get("bible-ref")) == (0, total_frames - 1, bible_ref)
        for t in transcripts
    )


@dataclass
class Rederiver:
    """Recomputes references and transcripts; records what it changed in ``changes`` and what it couldn't in ``skipped``."""

    overrides_dir: Path | None = None
    segments_dir: Path | None = None
    vref_path: Path = BUNDLED_VREF_PATH
    bible_path: Path = BUNDLED_BIBLE_PATH
    changes: list[dict[str, object]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._vref_map = load_vref_map(str(self.vref_path))
        self._verses = load_bible_lines(str(self.bible_path))
        self._overrides: dict[str, dict[str, str]] = {}
        if self.overrides_dir is not None:
            for path in sorted(self.overrides_dir.glob("*.csv")):
                self._overrides[path.stem] = read_overrides(path)
        # (project slug or "" for a file at the top level, video stem) -> annotation file
        self._segment_files: dict[tuple[str, str], Path] = {}
        if self.segments_dir is not None:
            for path in sorted(self.segments_dir.rglob(f"*{SEGMENTS_SUFFIX}")):
                project = "" if path.parent == self.segments_dir else path.parent.name
                self._segment_files[(project, path.name[: -len(SEGMENTS_SUFFIX)].lower())] = path
        logger.info(
            "Re-deriving references: %d override file(s) (%d rows), %d segment annotation(s)",
            len(self._overrides),
            sum(len(rows) for rows in self._overrides.values()),
            len(self._segment_files),
        )

    def resolve_ref(self, stored_ref: str, project_name: str, stem: str) -> tuple[str, str]:
        """The reference to use, and DBL's reference if an override replaced a different one."""
        dbl_ref = repair_backwards_verse_range(stored_ref)
        override = self._overrides.get(project_slug(project_name), {}).get(stem, "")
        if not override:
            return dbl_ref, ""
        return override, dbl_ref if dbl_ref and dbl_ref != override else ""

    def segment_file(self, project_name: str, stem: str) -> Path | None:
        """The verse-segment annotation for a video: in a folder named for its project, else at the top level."""
        return self._segment_files.get((project_slug(project_name), stem)) or self._segment_files.get(("", stem))

    def transcript(self, key: str, start: int, end: int, reference: str) -> dict[str, Any] | None:
        """One transcript entry, or ``None`` if the reference names no verse with English text."""
        try:
            text, vrefs = citation_to_text_and_vrefs(reference, self._vref_map, self._verses)
        except ValueError as error:
            logger.warning("%s: reference %r gives no verses (%s)", key, reference, error)
            return None
        if not text:
            return None
        return {"text": text, "start_frame": start, "end_frame": end, **BSB_TRANSCRIPT_INFO,
                VREF_KEY: vrefs, "bible-ref": reference}  # fmt: skip

    def __call__(
        self, key: str, subset: str, metadata_json: str | None, transcripts_json: str | None
    ) -> tuple[str | None, str | None]:
        """The sample's ``metadata_json`` and ``transcripts_json`` with references recomputed."""
        if metadata_json is None:
            self.skipped.append(key)
            return metadata_json, transcripts_json
        metadata = json.loads(metadata_json)
        if "project_name" not in metadata or "total_frames" not in metadata:
            logger.warning("%s: metadata has no project_name or total_frames; keeping its stored references", key)
            self.skipped.append(key)
            return metadata_json, transcripts_json
        stored = json.loads(transcripts_json) if transcripts_json else []
        stored_ref = metadata.get("bible-ref") or ""
        stem = video_stem(key, subset, metadata["project_name"])
        total_frames = int(metadata["total_frames"])

        bible_ref, dbl_ref = self.resolve_ref(stored_ref, metadata["project_name"], stem)
        annotation = self.segment_file(metadata["project_name"], stem)
        if annotation is not None:
            segments = segments_from_rows(read_segment_rows(annotation), total_frames)
        elif not is_whole_video(stored, stored_ref, total_frames):
            segments = [(int(t["start_frame"]), int(t["end_frame"]), t["bible-ref"]) for t in stored]
        else:
            segments = [(0, total_frames - 1, bible_ref)] if bible_ref else []
        transcripts = [t for start, end, ref in segments if (t := self.transcript(key, start, end, ref))]

        metadata["bible-ref"] = bible_ref
        if dbl_ref:
            metadata["dbl-bible-ref"] = dbl_ref
        new_metadata_json = json.dumps(metadata, ensure_ascii=False)
        new_transcripts_json = json.dumps(transcripts, ensure_ascii=False)

        old_vrefs = sorted({v for t in stored for v in t.get(VREF_KEY, [])})
        new_vrefs = sorted({v for t in transcripts for v in t[VREF_KEY]})
        old_spans = [(t.get("start_frame"), t.get("end_frame")) for t in stored]
        new_spans = [(t["start_frame"], t["end_frame"]) for t in transcripts]
        if (stored_ref, old_vrefs, old_spans) != (bible_ref, new_vrefs, new_spans):
            self.changes.append(
                {"key": key, "old_bible_ref": stored_ref, "new_bible_ref": bible_ref,
                 "old_verses": len(old_vrefs), "new_verses": len(new_vrefs),
                 "verses_added": len(set(new_vrefs) - set(old_vrefs)),
                 "verses_removed": len(set(old_vrefs) - set(new_vrefs)),
                 "old_segments": len(old_spans), "new_segments": len(new_spans)}
            )  # fmt: skip
        return new_metadata_json, new_transcripts_json

    def write_changes(self, output_dir: Path) -> Path | None:
        """Write ``rederived_changes.csv`` listing every sample whose reference, verses or segments changed."""
        if not self.changes:
            return None
        path = output_dir / "rederived_changes.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.changes[0]))
            writer.writeheader()
            writer.writerows(sorted(self.changes, key=lambda change: str(change["key"])))
        return path


def _default_dir(given: Path | None, default: Path, what: str) -> Path | None:
    """``given`` if set, else ``default`` if it exists; warns when neither gives a folder."""
    if given is not None:
        if not given.is_dir():
            raise FileNotFoundError(f"{what} folder not found: {given}")
        return given
    if default.is_dir():
        return default
    # e.g. a non-editable install, which has no data/ folder: the build would silently lose every fix in it
    logger.warning("No %s folder at %s; recomputing without %s", what, default, what)
    return None


def default_rederiver(overrides_dir: Path | None = None, segments_dir: Path | None = None) -> Rederiver:
    """
    A ``Rederiver`` using the given folders, else the repository's ``data/`` folders where they exist.

    A folder that was given but does not exist is an error. A missing default folder is logged as a
    warning, since a run from a non-editable install (no ``data/``) would otherwise drop the fixes quietly.
    """
    return Rederiver(
        overrides_dir=_default_dir(overrides_dir, DEFAULT_OVERRIDES_DIR, "reference overrides"),
        segments_dir=_default_dir(segments_dir, DEFAULT_SEGMENTS_DIR, "verse-segment annotations"),
    )
