"""
Sign-level ground truth for searching OSB by sign: the Avodah gloss annotations.

The annotations (``osb_glosses`` on the Hub, v1.4) mark 681 signs in 10 ASL
Chronological Bible Translation passage videos. They were made by Avodah's Deaf
annotator in ELAN, with ASL SignBank as the vocabulary, and mapped to ASL Citizen
glosses (``ASL Citizen Gloss``). They are licensed CC BY-SA 4.0 by Avodah, Inc.

Each row becomes one *occurrence*: a gloss at a time span in one video. Rows with
no ASL Citizen gloss (123 in v1.4, e.g. "(in vain)", "YAHWEH", "SIX-MONTHS") are
dropped, because queries and lookalike relevance are keyed on ASL Citizen glosses.
A repeated sign annotated as one span ("STEAL STEAL STEAL STEAL") stays one
occurrence.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

GLOSSES_URL = (
    "https://huggingface.co/datasets/bible-nlp/sign-bibles/resolve/{revision}/osb_glosses/osb_glosses_v1_4.parquet"
)
# The annotated files are passages of this project; OSB sample keys are the prefix plus the lower-cased file name.
VIDEO_ID_PREFIX = "ase_chronological_bible_translation_in_american_sign_language_119_introductions_and_passages_"
OCCURRENCE_COLUMNS = ["occurrence_id", "video_id", "gloss", "start_sec", "end_sec", "annotation"]

_CBT_NUMBER = re.compile(r"cbt-(\d+)", re.IGNORECASE)


def read_osb_glosses(source: str | Path | None = None, revision: str = "main") -> pd.DataFrame:
    """The raw annotation table, from a local parquet file or (by default) the Hub."""
    if source is not None and Path(source).exists():
        return pd.read_parquet(source)
    url = str(source) if source is not None else GLOSSES_URL.format(revision=revision)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return pd.read_parquet(io.BytesIO(response.content))


def video_id_from_file(file: str) -> str:
    """The OSB sample key of an annotated file, e.g. ``CBT-104-ase-3-Passage _ Paul Travels to Corinth``."""
    return VIDEO_ID_PREFIX + file.strip().lower()


def short_video_name(video_id: str) -> str:
    """``cbt-104`` for an annotated video's key."""
    match = _CBT_NUMBER.search(video_id)
    if match is None:
        raise ValueError(f"No CBT number in video id {video_id!r}")
    return f"cbt-{int(match.group(1)):03d}"


def occurrences_from_glosses(raw: pd.DataFrame) -> pd.DataFrame:
    """
    One row per annotated sign with an ASL Citizen gloss.

    Columns: ``occurrence_id`` (``cbt-104#007``: video, then position in time order),
    ``video_id`` (OSB sample key), ``gloss`` (ASL Citizen gloss), ``start_sec``,
    ``end_sec`` and ``annotation`` (the annotator's original label).
    """
    gloss = raw["ASL Citizen Gloss"].astype("string").str.strip()
    has_gloss = gloss.notna() & (gloss != "")
    dropped = int((~has_gloss).sum())
    if dropped:
        logger.info("Dropping %d of %d annotations with no ASL Citizen gloss", dropped, len(raw))

    occ = pd.DataFrame(
        {
            "video_id": raw.loc[has_gloss, "file"].map(video_id_from_file),
            "gloss": gloss[has_gloss].astype(str),
            "start_sec": raw.loc[has_gloss, "Begin Time - ss.msec"].astype(float),
            "end_sec": raw.loc[has_gloss, "End Time - ss.msec"].astype(float),
            "annotation": raw.loc[has_gloss, "Sign"].astype(str).str.strip(),
        }
    )
    bad = occ["end_sec"] < occ["start_sec"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} annotations end before they start")
    occ = occ.sort_values(["video_id", "start_sec", "end_sec", "gloss"], kind="stable").reset_index(drop=True)
    position = occ.groupby("video_id").cumcount()
    occ.insert(
        0, "occurrence_id", [f"{short_video_name(v)}#{n:03d}" for v, n in zip(occ["video_id"], position, strict=True)]
    )
    return occ[OCCURRENCE_COLUMNS]


def load_occurrences(source: str | Path | None = None, revision: str = "main") -> pd.DataFrame:
    return occurrences_from_glosses(read_osb_glosses(source, revision))
