"""
The hand-made verse-segment annotations of the ASL videos, kept in ``data/ase_verse_segments``.

Each ``<video stem>.ocr.manualedit.csv`` has ``frame_index,text`` rows: a segment starts at each
``frame_index`` and runs to the frame before the next row; an empty ``text`` starts a stretch that
belongs to no segment. ``prepare_webdataset.build_transcripts`` reads these files from beside each
video, so ``install`` copies them there before a rebuild.

Usage:
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.ase_verse_segments check
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.ase_verse_segments install VIDEO_DIR [--dry-run]
"""

import argparse
import csv
import itertools
import logging
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_map,
)

logger = logging.getLogger(__name__)

ANNOTATIONS_DIR = Path(__file__).resolve().parents[4] / "data" / "ase_verse_segments"
SUFFIX = ".ocr.manualedit.csv"


@dataclass(frozen=True)
class Row:
    frame_index: int
    text: str


def read_rows(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Row(int(r["frame_index"]), (r["text"] or "").strip()) for r in csv.DictReader(f)]


def annotation_files(root: Path = ANNOTATIONS_DIR) -> list[Path]:
    return sorted(root.rglob(f"*{SUFFIX}"))


def problems(path: Path, vref_map: dict[str, int], verses: list[str]) -> list[str]:
    """What is wrong with one annotation file: unordered rows, repeated refs, refs with no verses."""
    found = []
    rows = read_rows(path)
    for prev, row in itertools.pairwise(rows):
        if row.frame_index <= prev.frame_index:
            found.append(f"frame {row.frame_index} does not come after {prev.frame_index}")
        if row.text and row.text.replace(" ", "") == prev.text.replace(" ", ""):
            found.append(f"frame {row.frame_index} repeats {row.text!r}")
    for row in rows:
        if not row.text:
            continue
        if "," in row.text.split(":", 1)[0]:
            found.append(f"frame {row.frame_index}: comma before the chapter in {row.text!r}")
        try:
            citation_to_text_and_vrefs(row.text, vref_map, verses)
        except ValueError as error:
            found.append(f"frame {row.frame_index}: {error}")
    return found


def check(root: Path = ANNOTATIONS_DIR) -> int:
    vref_map = load_vref_map(str(BUNDLED_BIBLE_PATH.parent / "vref.txt"))
    verses = load_bible_lines(str(BUNDLED_BIBLE_PATH))
    count = 0
    for path in annotation_files(root):
        for problem in problems(path, vref_map, verses):
            logger.warning("%s: %s", path.relative_to(root), problem)
            count += 1
    logger.info("%d files, %d problems", len(annotation_files(root)), count)
    return count


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def install(video_dir: Path, root: Path = ANNOTATIONS_DIR, dry_run: bool = False) -> list[Path]:
    """
    Copy each annotation beside the video it belongs to (matched on the lowercased file stem,
    as the WebDataset keys are). Returns the files written.
    """
    by_stem: dict[str, list[Path]] = {}
    for video in video_dir.rglob("*.mp4"):
        by_stem.setdefault(video.stem.lower(), []).append(video)
    written = []
    for path in annotation_files(root):
        stem = path.name.removesuffix(SUFFIX)
        project = path.parent.name
        videos = by_stem.get(stem, [])
        if len(videos) > 1:  # the same file name in both projects: keep the one under a folder named for this project
            videos = [v for v in videos if any(_slug(part) == _slug(project) for part in v.parent.parts)]
        if len(videos) != 1:
            logger.warning("%s/%s: %d matching videos, skipped", project, path.name, len(videos))
            continue
        target = videos[0].with_suffix(SUFFIX)
        logger.info("%s -> %s", path.relative_to(root), target)
        if not dry_run:
            shutil.copyfile(path, target)
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Check every annotation file")
    install_parser = sub.add_parser("install", help="Copy the annotations beside the videos for a rebuild")
    install_parser.add_argument("video_dir", type=Path)
    install_parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "check":
        raise SystemExit(1 if check() else 0)
    install(args.video_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
