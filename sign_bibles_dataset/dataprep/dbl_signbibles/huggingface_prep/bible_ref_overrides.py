"""
Bible references that fill in or correct DBL's, kept in ``data/bible_ref_overrides``.

Each ``<project slug>.csv`` has one row per video: ``video`` (the lowercased file stem, as in the
WebDataset keys), ``bible-ref``, and ``evidence`` (where the reference came from). The file is named
for the project as ``WebDatasetCreator`` slugs it, e.g.
``chronological_bible_translation_in_south_sudanese_sign_language.csv``.
``prepare_webdataset`` uses an override in place of the ``metadata.xml`` reference, which it keeps in
``dbl-bible-ref`` when the two differ (see ``resolve_bible_ref``). Most overrides fill in videos with no
reference. Some correct one that evidence shows is wrong, such as CBS story 5 (Noah), whose DBL reference
leaves out Genesis 6.

Usage:
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.bible_ref_overrides check
"""

import argparse
import csv
import logging
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_map,
)

logger = logging.getLogger(__name__)

OVERRIDES_DIR = Path(__file__).resolve().parents[4] / "data" / "bible_ref_overrides"
COLUMNS = ["video", "bible-ref", "evidence"]


def project_slug(project_name: str) -> str:
    """The project's name as ``WebDatasetCreator._slugify`` writes it in sample keys."""
    text = re.sub(r"[^\w\s-]", "", project_name.lower())
    return re.sub(r"[\s_-]+", "_", text).strip("_")


def read_overrides(path: Path) -> dict[str, str]:
    """Video stem -> bible-ref for one project file. Raises on a repeated video or missing columns."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path.name}: columns {reader.fieldnames}, expected {COLUMNS}")
        refs: dict[str, str] = {}
        for row in reader:
            video = row["video"].strip()
            if video in refs:
                raise ValueError(f"{path.name}: {video!r} appears twice")
            refs[video] = row["bible-ref"].strip()
    return refs


@cache
def _project_overrides(slug: str, root: Path) -> dict[str, str]:
    path = root / f"{slug}.csv"
    return read_overrides(path) if path.is_file() else {}


def override_for(project_name: str, video_path: Path, root: Path = OVERRIDES_DIR) -> str:
    """The override reference for a video, or an empty string if there is none."""
    return _project_overrides(project_slug(project_name), root).get(video_path.stem.lower(), "")


def resolve_bible_ref(dbl_ref: str, project_name: str, video_path: Path, root: Path = OVERRIDES_DIR) -> tuple[str, str]:
    """
    The reference to use for a video, and DBL's reference if the override replaced a different one.

    An override wins over DBL's reference. The second value is empty unless DBL gave a reference that
    the override changed, so a correction keeps DBL's original next to it.
    """
    override = override_for(project_name, video_path, root)
    if not override:
        return dbl_ref, ""
    replaced = dbl_ref if dbl_ref and dbl_ref != override else ""
    if replaced:
        logger.info("%s: override %r replaces DBL reference %r", video_path.name, override, dbl_ref)
    return override, replaced


def check(root: Path = OVERRIDES_DIR) -> int:
    """Log every reference that does not resolve to verses; return how many there are."""
    vref_map = load_vref_map(str(BUNDLED_BIBLE_PATH.parent / "vref.txt"))
    verses = load_bible_lines(str(BUNDLED_BIBLE_PATH))
    count = rows = 0
    for path in sorted(root.glob("*.csv")):
        for video, ref in read_overrides(path).items():
            rows += 1
            try:
                citation_to_text_and_vrefs(ref, vref_map, verses)
            except ValueError as error:
                logger.warning("%s: %s: %s", path.name, video, error)
                count += 1
            if not ref:
                logger.warning("%s: %s has an empty reference", path.name, video)
                count += 1
    logger.info("%d overrides, %d problems", rows, count)
    return count


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Check that every override reference resolves to verses")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "check":
        raise SystemExit(1 if check() else 0)


if __name__ == "__main__":
    main()
