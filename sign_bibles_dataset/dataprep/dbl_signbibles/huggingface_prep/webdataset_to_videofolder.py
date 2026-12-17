"""
Convert Sign Bibles WebDataset shards to a HuggingFace VideoFolder layout.

Motivation: in WebDataset form each sample's mp4 is one Arrow binary value, and videos over
~2 GB fail with ``ArrowCapacityError`` (BibleNLP/sign-bibles-dataset#22). In a VideoFolder,
the mp4 stays a separate file that ``metadata.parquet`` references by path, so the video bytes
never enter an Arrow array, and the samples ``prepare_webdataset.py --remove-large-files`` had to
drop can be published.

Output layout, mirroring the WebDataset repo's ``<subset>/<project>/shard_NNNNN-<split>.tar``::

    <output_dir>/
        README.md                     # YAML configs: all, one per subset, one per project
        duplicates.csv                # only if a key was found in more than one shard
        <subset>/<project>/<split>/shard_NNNNN/
            metadata.parquet          # one row per sample; `file_name` -> the `video` column
            videos/<key>.mp4
            sidecars/<key>.<suffix>   # poses, autosegmentation, ELAN; `*_path` columns

One folder per source shard keeps each folder small, and lets the repo be built and uploaded a
few shards at a time (``videofolder_incremental.py``). Every ``metadata.parquet`` has the same
schema (``metadata_schema``), so configs that combine folders load, whichever shards were
converted together.

Sidecar columns are named ``*_path`` on purpose: the folder builder turns every
``*_file_name`` column into a Video feature. They hold paths relative to the repository root, so
``huggingface_hub.hf_hub_download(repo_id, filename=row["pose_mediapipe_path"], repo_type="dataset")``
downloads one.

Inputs are ``.tar`` shards, extracted shard folders, or folders that contain either (searched
recursively). Subset, project and split come from the shard's path when it follows the
``<subset>/<project>/shard_NNNNN-<split>`` pattern; otherwise the subset is the key's prefix, the
project is ``default`` and the split is ``train``.

A key found in more than one shard (the published repo has 376, some across splits) is kept from
the first shard in sorted path order and listed in ``duplicates.csv``; ``--on-duplicate error``
stops instead.

Each sample's ``bible-ref``, transcripts and ``biblenlp_vrefs`` are recomputed with the current code
(``rederive.Rederiver``) rather than copied from the shards, so fixes made since the shards were built
(versification, backwards ranges, reference overrides in ``data/bible_ref_overrides``, ASL verse segments
in ``data/ase_verse_segments``) reach the converted repo. ``rederived_changes.csv`` lists every sample
that changed. ``--keep-hub-refs`` copies the shards' values unchanged.

Example:
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder \
        webdataset/ videofolder_out
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder \
        webdataset/ase videofolder_out --repo-id cdleong/test-videofolder-big-files --upload

"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import tarfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from tqdm import tqdm

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.rederive import Rederiver, default_rederiver

logger = logging.getLogger(__name__)

VIDEO_SUFFIX = "mp4"
METADATA_SUFFIX = "json"
TRANSCRIPTS_SUFFIX = "transcripts.json"
VREF_KEY = "biblenlp-vref"
UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
KNOWN_SIDECAR_COLUMNS = {
    "pose-mediapipe.pose": "pose_mediapipe_path",
    "pose-dwpose.npz": "pose_dwpose_path",
}
# Suffixes matched from the end of a member name, so a key that itself contains dots (e.g. eth
# "... orders bad spirits out." -> member "...out..mp4") still splits correctly. Longest first.
KNOWN_SUFFIXES = sorted(
    [VIDEO_SUFFIX, METADATA_SUFFIX, TRANSCRIPTS_SUFFIX, *KNOWN_SIDECAR_COLUMNS], key=len, reverse=True
)
SEGMENTATION_SUFFIX = re.compile(r"\.(model_[A-Za-z0-9_-]+\.(?:eaf|autosegmented_segments\.json))$")
SHARD_NAME = re.compile(r"^(?P<name>shard_\d+)-(?P<split>[A-Za-z]+)$")
DEFAULT_SPLIT = "train"
PARTIAL_SUFFIX = ".part"  # a download in progress (fetch_large_samples)
DEFAULT_PROJECT = "default"
SPLIT_ORDER = ("train", "val", "validation", "test")

README_HEADER = """---
license: cc-by-sa-4.0
{configs}
---

# {title}

Open Sign Bibles in a VideoFolder layout, so videos larger than 2 GB load
(see [BibleNLP/sign-bibles-dataset#22](https://github.com/BibleNLP/sign-bibles-dataset/issues/22)).

- `<subset>/<project>/<split>/<shard>/metadata.parquet`: one row per sample; `file_name` becomes the `video` column.
- `<subset>/<project>/<split>/<shard>/videos/`: original mp4 files.
- `<subset>/<project>/<split>/<shard>/sidecars/`: pose files, automatic segmentation and ELAN files, referenced by
  the `*_path` columns (paths from the repository root).

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ds = load_dataset("{repo_id}", "{example_config}", split="train", streaming=True)
row = next(iter(ds))
video = row["video"]  # torchcodec VideoDecoder
pose_file = hf_hub_download("{repo_id}", filename=row["pose_mediapipe_path"], repo_type="dataset")
```

Generated by `webdataset_to_videofolder.py` in
[sign-bibles-dataset](https://github.com/BibleNLP/sign-bibles-dataset).
"""


class ConversionError(ValueError):
    """Raised when the input does not contain usable WebDataset samples."""


@dataclass(frozen=True)
class ShardInfo:
    """Where a shard sits in the WebDataset repo: ``<subset>/<project>/shard_NNNNN-<split>``."""

    path: Path
    subset: str | None
    project: str
    split: str
    name: str = "shard_00000"  # output folder of the shard's samples, inside its split folder


@dataclass
class SampleFiles:
    """Source files for one WebDataset sample, keyed by suffix (e.g. ``pose-mediapipe.pose``)."""

    key: str
    shard: ShardInfo
    sources: dict[str, Path | tuple[Path, str]] = field(default_factory=dict)

    @property
    def subset(self) -> str:
        """The shard's subset folder, else the key's prefix (``ase_...`` -> ``ase``)."""
        return self.shard.subset or safe_name(self.key.split("_", 1)[0]) or "unknown"

    @property
    def directory(self) -> str:
        """Output folder of this sample, relative to the output root."""
        return f"{self.subset}/{self.shard.project}/{self.shard.split}/{self.shard.name}"


@dataclass(frozen=True)
class Duplicate:
    """A key found again in another shard; the first occurrence (``kept``) wins."""

    key: str
    kept: ShardInfo
    dropped: ShardInfo


def split_key_and_suffix(name: str) -> tuple[str, str]:
    """
    Split a WebDataset member name into key and suffix.

    Known suffixes are matched from the end, so keys containing dots survive; anything else splits
    at the first dot of the basename, like webdataset does.
    """
    basename = name.rsplit("/", 1)[-1]
    match = SEGMENTATION_SUFFIX.search(basename)  # before KNOWN_SUFFIXES, which would match its ".json"
    if match and match.start() > 0:
        return basename[: match.start()], match.group(1)
    for suffix in KNOWN_SUFFIXES:
        key = basename.removesuffix(f".{suffix}")
        if key != basename and key:
            return key, suffix
    key, dot, suffix = basename.partition(".")
    if not dot or not key or not suffix:
        raise ConversionError(f"Not a WebDataset member name (expected <key>.<suffix>): {name!r}")
    return key, suffix


def safe_name(text: str) -> str:
    """Replace characters that are awkward in Hub paths and URLs."""
    return UNSAFE_CHARS.sub("_", text).strip("_.")


def sidecar_column(suffix: str) -> str:
    """
    Column name for a sidecar file's relative path.

    ``pose-mediapipe.pose`` -> ``pose_mediapipe_path``; otherwise e.g.
    ``model_e1s-1.eaf`` -> ``model_e1s_1_eaf_path``. Never ends in ``_file_name``.
    """
    if suffix in KNOWN_SIDECAR_COLUMNS:
        return KNOWN_SIDECAR_COLUMNS[suffix]
    return f"{safe_name(suffix.replace('-', '_').replace('.', '_')).lower()}_path"


def shard_info(path: Path) -> ShardInfo:
    """Read subset, project and split from a shard's path (``.tar`` file or extracted folder)."""
    stem = path.name.removesuffix(".tar")
    match = SHARD_NAME.match(stem)
    if match is None:
        logger.warning("Shard name %r is not shard_NNNNN-<split>; using split %r", path.name, DEFAULT_SPLIT)
        name = safe_name(stem) or "shard"
        return ShardInfo(path=path, subset=None, project=DEFAULT_PROJECT, split=DEFAULT_SPLIT, name=name)
    parents = path.resolve().parents
    if len(parents) >= 2:
        project, subset = parents[0].name, parents[1].name
        return ShardInfo(
            path=path, subset=safe_name(subset), project=safe_name(project), split=match["split"], name=match["name"]
        )
    return ShardInfo(path=path, subset=None, project=DEFAULT_PROJECT, split=match["split"], name=match["name"])


def expand_inputs(inputs: Iterable[Path]) -> list[tuple[ShardInfo, list[tuple[Path, str]] | None]]:
    """
    Turn inputs into shards, in sorted path order.

    Each shard is ``(info, members)``: ``members`` is None for a ``.tar`` (read later), else the
    files of an extracted shard folder as ``(path, name)``.
    """
    shards: dict[Path, list[tuple[Path, str]] | None] = {}
    for input_path in inputs:
        if input_path.is_dir():
            loose: dict[Path, list[tuple[Path, str]]] = defaultdict(list)
            for path in sorted(input_path.rglob("*")):
                if not path.is_file() or path.suffix == PARTIAL_SUFFIX:
                    continue
                if path.suffix == ".tar" and tarfile.is_tarfile(path):
                    shards[path] = None
                else:
                    loose[path.parent].append((path, path.name))
            shards.update(loose)
        elif tarfile.is_tarfile(input_path):
            shards[input_path] = None
        else:
            raise ConversionError(f"Input is neither a directory nor a tar file: {input_path}")
    return [(shard_info(path), shards[path]) for path in sorted(shards)]


def collect_samples(inputs: list[Path], on_duplicate: str = "first") -> tuple[dict[str, SampleFiles], list[Duplicate]]:
    """Group files from extracted folders and tar shards by WebDataset key."""
    samples: dict[str, SampleFiles] = {}
    duplicates: list[Duplicate] = []
    for info, members in expand_inputs(inputs):
        named_sources: list[tuple[str, Path | tuple[Path, str]]]
        if members is None:
            with tarfile.open(info.path) as tar:
                named_sources = [(m.name, (info.path, m.name)) for m in tar.getmembers() if m.isfile()]
        else:
            named_sources = [(name, path) for path, name in members]
        parsed = [(split_key_and_suffix(name), source) for name, source in named_sources]
        if info.subset and not all(key.startswith(f"{info.subset}_") for (key, _), _ in parsed):
            # the folder above the project is not a subset folder (keys start with their subset)
            info = ShardInfo(path=info.path, subset=None, project=DEFAULT_PROJECT, split=info.split, name=info.name)
        shard_samples: dict[str, SampleFiles] = {}
        for (key, suffix), source in parsed:
            shard_samples.setdefault(key, SampleFiles(key, info)).sources[suffix] = source
        for key, sample in shard_samples.items():
            if key in samples:
                duplicate = Duplicate(key=key, kept=samples[key].shard, dropped=info)
                if on_duplicate == "error":
                    raise ConversionError(f"Key {key!r} is in {duplicate.kept.path} and {info.path}")
                duplicates.append(duplicate)
                continue
            samples[key] = sample
    if not samples:
        raise ConversionError(f"No files found in {inputs}")
    return samples, duplicates


def place_file(source: Path | tuple[Path, str], destination: Path, link: bool) -> int:
    """Hard-link (if requested and possible), copy, or extract ``source`` to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if isinstance(source, tuple):
        tar_path, member_name = source
        with tarfile.open(tar_path) as tar:
            extracted = tar.extractfile(member_name)
            if extracted is None:
                raise ConversionError(f"Could not read {member_name} from {tar_path}")
            with extracted, destination.open("wb") as out:
                shutil.copyfileobj(extracted, out, length=16 * 1024 * 1024)
    elif link:
        try:
            os.link(source, destination)
        except OSError as error:
            logger.debug("Hard link failed (%s); copying %s", error, source.name)
            shutil.copy2(source, destination)
    else:
        shutil.copy2(source, destination)
    return destination.stat().st_size


def read_text_source(source: Path | tuple[Path, str]) -> str:
    """Read a small text member from a folder or tar shard."""
    if isinstance(source, tuple):
        tar_path, member_name = source
        with tarfile.open(tar_path) as tar:
            extracted = tar.extractfile(member_name)
            if extracted is None:
                raise ConversionError(f"Could not read {member_name} from {tar_path}")
            with extracted:
                return extracted.read().decode("utf-8")
    return source.read_text(encoding="utf-8")


def vrefs_from_transcripts(transcripts_json: str | None) -> list[int]:
    """Sorted unique vref indices across all transcript segments."""
    if transcripts_json is None:
        return []
    transcripts = json.loads(transcripts_json)
    return sorted({int(vref) for segment in transcripts for vref in segment.get(VREF_KEY, [])})


def convert_sample(
    sample: SampleFiles, output_dir: Path, link: bool, rederive: Rederiver | None = None
) -> dict[str, object]:
    """
    Lay out one sample's files and return its metadata row.

    With ``rederive``, the sample's reference and transcripts are recomputed with the current code
    instead of copied from the shard (see ``rederive``).
    """
    if VIDEO_SUFFIX not in sample.sources:
        raise ConversionError(f"Sample has no .{VIDEO_SUFFIX}: {sample.key}")
    stem = safe_name(sample.key)
    directory = sample.directory

    video_rel = f"videos/{stem}.{VIDEO_SUFFIX}"  # relative to this folder's metadata.parquet
    video_size = place_file(sample.sources[VIDEO_SUFFIX], output_dir / directory / video_rel, link=link)

    metadata_json = read_text_source(sample.sources[METADATA_SUFFIX]) if METADATA_SUFFIX in sample.sources else None
    transcripts_json = (
        read_text_source(sample.sources[TRANSCRIPTS_SUFFIX]) if TRANSCRIPTS_SUFFIX in sample.sources else None
    )
    if rederive is not None:
        metadata_json, transcripts_json = rederive(sample.key, sample.subset, metadata_json, transcripts_json)

    row: dict[str, object] = {
        "file_name": video_rel,
        "key": sample.key,
        "subset": sample.subset,
        "project": sample.shard.project,
        "split": sample.shard.split,
        "shard": sample.shard.name,
        "video_size_bytes": video_size,
        "metadata_json": metadata_json,
        "transcripts_json": transcripts_json,
        "biblenlp_vrefs": vrefs_from_transcripts(transcripts_json),
    }
    for suffix, source in sorted(sample.sources.items()):
        if suffix in {VIDEO_SUFFIX, METADATA_SUFFIX, TRANSCRIPTS_SUFFIX}:
            continue
        sidecar_rel = f"{directory}/sidecars/{stem}.{suffix}"  # relative to the repository root
        place_file(source, output_dir / sidecar_rel, link=link)
        row[sidecar_column(suffix)] = sidecar_rel
    return row


def iter_rows(
    samples: dict[str, SampleFiles], output_dir: Path, link: bool, rederive: Rederiver | None = None
) -> Iterator[dict[str, object]]:
    """Convert samples in key order, with a progress bar."""
    stems: dict[tuple[str, str], str] = {}
    for key in tqdm(sorted(samples), desc="Converting samples"):
        sample = samples[key]
        slot = (sample.directory, safe_name(key))
        if slot in stems:
            raise ConversionError(f"Keys {stems[slot]!r} and {key!r} map to the same file name")
        stems[slot] = key
        yield convert_sample(sample, output_dir, link=link, rederive=rederive)


BASE_SCHEMA = pa.schema(
    [
        ("file_name", pa.string()),
        ("key", pa.string()),
        ("subset", pa.string()),
        ("project", pa.string()),
        ("split", pa.string()),
        ("shard", pa.string()),
        ("video_size_bytes", pa.int64()),
        ("metadata_json", pa.string()),
        ("transcripts_json", pa.string()),
        ("biblenlp_vrefs", pa.list_(pa.int64())),
    ]
)


def metadata_schema(sidecar_columns: Iterable[str]) -> pa.Schema:
    """The fixed columns plus one string column per sidecar, sorted, so every file matches."""
    schema = BASE_SCHEMA
    for column in sorted(set(sidecar_columns) - set(BASE_SCHEMA.names)):
        schema = schema.append(pa.field(column, pa.string()))
    return schema


def write_metadata(rows: list[dict[str, object]], output_dir: Path, sidecar_columns: Iterable[str] = ()) -> list[Path]:
    """
    Write one metadata.parquet per ``<subset>/<project>/<split>/<shard>`` folder.

    All files share one schema: the sidecar columns of these rows plus ``sidecar_columns`` (pass
    every column the whole repo has when converting a few shards at a time), null where a sample
    has no such file. So configs that combine folders load without schema conflicts.
    """
    schema = metadata_schema({column for row in rows for column in row} | set(sidecar_columns))
    table = pa.Table.from_pylist([{column: row.get(column) for column in schema.names} for row in rows], schema=schema)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[f"{row['subset']}/{row['project']}/{row['split']}/{row['shard']}"].append(index)
    paths = []
    for directory, indices in sorted(groups.items()):
        path = output_dir / directory / "metadata.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.take(indices), path)
        paths.append(path)
    return paths


def _split_sort_key(split: str) -> tuple[int, str]:
    return (SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER), split)


def _config_yaml(name: str, prefix: str, splits: Iterable[str], default: bool = False) -> list[str]:
    lines = [f"  - config_name: {name}"]
    if default:
        lines.append("    default: true")
    lines.append("    data_files:")
    for split in sorted(splits, key=_split_sort_key):
        lines += [
            f"      - split: {split}",
            "        path:",
            f"          - '{prefix}/{split}/*/metadata.parquet'",
            f"          - '{prefix}/{split}/*/videos/*'",
        ]
    return lines


def readme_configs(rows: Iterable[dict[str, object]]) -> list[str]:
    """
    YAML ``configs``: ``all`` (default), one per subset and one per project, each with its splits.

    ``rows`` need only ``subset``, ``project`` and ``split``.

    Names follow the WebDataset repo's card, so ``load_dataset(repo, "ase")`` keeps working.
    """
    layout: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in rows:
        layout[str(row["subset"])][str(row["project"])].add(str(row["split"]))
    all_splits = {split for projects in layout.values() for splits in projects.values() for split in splits}
    lines = ["configs:", *_config_yaml("all", "*/*", all_splits, default=True)]
    taken = {"all"}
    for subset, projects in sorted(layout.items()):
        lines += _config_yaml(subset, f"{subset}/*", set().union(*projects.values()))
        taken.add(subset)
    for subset, projects in sorted(layout.items()):
        for project, splits in sorted(projects.items()):
            name = project if project not in taken else f"{subset}_{project}"
            if name in taken:
                continue  # e.g. a lone "default" project would repeat its subset config
            lines += _config_yaml(name, f"{subset}/{project}", splits)
            taken.add(name)
    return lines


def write_readme(output_dir: Path, repo_id: str, rows: list[dict[str, object]]) -> Path:
    """Write README.md whose YAML restricts data files to the metadata and videos."""
    readme_path = output_dir / "README.md"
    example = sorted({str(row["subset"]) for row in rows})[0]
    text = README_HEADER.format(
        configs="\n".join(readme_configs(rows)), title=repo_id, repo_id=repo_id, example_config=example
    )
    readme_path.write_text(text, encoding="utf-8", newline="\n")
    return readme_path


def write_duplicates(duplicates: list[Duplicate], output_dir: Path) -> Path | None:
    """List keys found in more than one shard, with the shard kept and the one dropped."""
    path = output_dir / "duplicates.csv"
    if not duplicates:
        path.unlink(missing_ok=True)
        return None
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "kept_shard", "kept_split", "dropped_shard", "dropped_split"])
        for duplicate in duplicates:
            writer.writerow(
                [
                    duplicate.key,
                    duplicate.kept.path.as_posix(),
                    duplicate.kept.split,
                    duplicate.dropped.path.as_posix(),
                    duplicate.dropped.split,
                ]
            )
    return path


def add_rederive_arguments(parser: argparse.ArgumentParser) -> None:
    """The command-line options that control ``rederive``."""
    parser.add_argument(
        "--keep-hub-refs",
        action="store_true",
        help="Copy bible-ref and transcripts from the shards instead of recomputing them",
    )
    parser.add_argument(
        "--bible-ref-overrides",
        type=Path,
        default=None,
        help="Folder of <project slug>.csv reference overrides (default: data/bible_ref_overrides, if present)",
    )
    parser.add_argument(
        "--segment-annotations",
        type=Path,
        default=None,
        help="Folder of <video>.ocr.manualedit.csv verse segments (default: data/ase_verse_segments, if present)",
    )


def rederiver_from_args(args: argparse.Namespace) -> Rederiver | None:
    """The ``Rederiver`` the options ask for, or ``None`` for ``--keep-hub-refs``."""
    if args.keep_hub_refs:
        return None
    return default_rederiver(args.bible_ref_overrides, args.segment_annotations)


def main() -> None:
    """Convert inputs to a VideoFolder and optionally upload it."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("inputs", type=Path, nargs="+", help="Shards (.tar or extracted folders) or folders of them")
    parser.add_argument("output_dir", type=Path, help="Output folder (created if missing)")
    parser.add_argument(
        "--repo-id",
        default="cdleong/test-videofolder-big-files",
        help="Dataset repo used in README.md and for --upload",
    )
    parser.add_argument("--copy", action="store_true", help="Always copy files (default: hard-link when possible)")
    parser.add_argument(
        "--on-duplicate",
        choices=["first", "error"],
        default="first",
        help="A key in more than one shard: keep the first in sorted path order (listed in duplicates.csv), or stop",
    )
    add_rederive_arguments(parser)
    parser.add_argument("--upload", action="store_true", help="Create the dataset repo if needed and upload")
    parser.add_argument("--public", action="store_true", help="Create the repo as public (default: private)")
    parser.add_argument("--token", default=None, help="HF token (default: cached login or HF_TOKEN)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    samples, duplicates = collect_samples(args.inputs, on_duplicate=args.on_duplicate)
    logger.info("Found %d sample(s); %d duplicate key(s) skipped", len(samples), len(duplicates))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rederive = rederiver_from_args(args)
    rows = list(iter_rows(samples, args.output_dir, link=not args.copy, rederive=rederive))
    metadata_paths = write_metadata(rows, args.output_dir)
    if rederive is not None:
        changes_path = rederive.write_changes(args.output_dir)
        logger.info(
            "Re-derived references: %d sample(s) changed%s, %d kept as stored (no metadata to work from)",
            len(rederive.changes),
            f", see {changes_path}" if changes_path else "",
            len(rederive.skipped),
        )
    readme_path = write_readme(args.output_dir, args.repo_id, rows)
    duplicates_path = write_duplicates(duplicates, args.output_dir)
    largest = max(int(row["video_size_bytes"]) for row in rows)
    logger.info(
        "Wrote %d metadata.parquet file(s) and %s; largest video %.2f GB",
        len(metadata_paths),
        readme_path,
        largest / 1e9,
    )
    if duplicates_path:
        logger.warning("%d key(s) were in more than one shard; see %s", len(duplicates), duplicates_path)

    if args.upload:
        api = HfApi(token=args.token)
        api.create_repo(args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
        if args.public:
            # create_repo(exist_ok=True) leaves an existing repo's visibility unchanged
            api.update_repo_settings(args.repo_id, private=False, repo_type="dataset")
        # upload_large_folder was removed in huggingface_hub 2.x; upload_folder handles large files via Xet
        commit = api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message="Upload VideoFolder",
            ignore_patterns=[".cache/**"],
        )
        logger.info("Uploaded: %s", commit.commit_url)
    else:
        logger.info("Check the output, then rerun with --upload")


if __name__ == "__main__":
    main()
