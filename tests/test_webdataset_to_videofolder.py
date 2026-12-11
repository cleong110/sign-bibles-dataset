"""Tests for converting WebDataset samples to a VideoFolder layout."""

import csv
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder import (
    ConversionError,
    collect_samples,
    iter_rows,
    readme_configs,
    sidecar_column,
    split_key_and_suffix,
    write_duplicates,
    write_metadata,
    write_readme,
)

KEY_WITH_DWPOSE = "ase_cbt_expanded_cbt-119-ase-3-passage _ the beast from the sea"
KEY_WITHOUT_DWPOSE = "ase_cbt_cbt-001-ase-3-passage _ god creates the world"
KEY_ENDING_IN_DOT = "eth_cbs_cbs-050-eth-5-dialogue _ jesus calms the storm and orders bad spirits out."
PROJECT = "chronological_bible_translation_in_american_sign_language"
TRANSCRIPTS = [
    {"start_frame": 0, "end_frame": 25, "text": "In the beginning", "biblenlp-vref": [0, 1]},
    {"start_frame": 25, "end_frame": 50, "text": "and the earth", "biblenlp-vref": [1, 2]},
]


def _write_sample(directory: Path, key: str, video_bytes: bytes | None = None, dwpose: bool = False) -> None:
    (directory / f"{key}.mp4").write_bytes(video_bytes or b"not really a video")
    (directory / f"{key}.json").write_text(json.dumps({"total_frames": 50}), encoding="utf-8")
    (directory / f"{key}.transcripts.json").write_text(json.dumps(TRANSCRIPTS), encoding="utf-8")
    (directory / f"{key}.pose-mediapipe.pose").write_bytes(b"pose")
    (directory / f"{key}.model_e1s-1.eaf").write_text("<ANNOTATION_DOCUMENT/>", encoding="utf-8")
    if dwpose:
        (directory / f"{key}.pose-dwpose.npz").write_bytes(b"npz")


def _make_shard_dir(directory: Path, keys: tuple[str, ...] | None = None, video_bytes: bytes | None = None) -> Path:
    directory.mkdir(parents=True)
    for key in keys or (KEY_WITH_DWPOSE, KEY_WITHOUT_DWPOSE):
        _write_sample(directory, key, video_bytes, dwpose=key == KEY_WITH_DWPOSE)
    return directory


def _tar_folder(folder: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tar:
        for path in sorted(folder.iterdir()):
            tar.add(path, arcname=path.name)
    return tar_path


def _make_repo(root: Path, video_bytes: bytes | None = None) -> Path:
    """A small WebDataset repo: ase train (2 samples) + ase test (1) as tars, eth train as a folder."""
    staging = root / "staging"
    ase = root / "webdataset" / "ase" / PROJECT
    _tar_folder(_make_shard_dir(staging / "a", video_bytes=video_bytes), ase / "shard_00000-train.tar")
    test_key = "ase_cbt_cbt-002-ase-3-passage _ god creates the first man and woman"
    _tar_folder(_make_shard_dir(staging / "b", (test_key,), video_bytes), ase / "shard_00001-test.tar")
    eth = root / "webdataset" / "eth" / "chronological_bible_translation_in_ethiopian_sign_language"
    _make_shard_dir(eth / "shard_00000-train", (KEY_ENDING_IN_DOT,), video_bytes)
    return root / "webdataset"


def _convert(inputs: list[Path], output_dir: Path, on_duplicate: str = "first") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, duplicates = collect_samples(inputs, on_duplicate=on_duplicate)
    rows = list(iter_rows(samples, output_dir, link=True))
    write_metadata(rows, output_dir)
    write_readme(output_dir, "test/repo", rows)
    write_duplicates(duplicates, output_dir)
    return output_dir


def _rows(output_dir: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(output_dir.rglob("metadata.parquet")):
        for row in pq.read_table(path).to_pylist():
            row["_metadata_dir"] = path.parent
            rows[row["key"]] = row
    return rows


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("dir/a b _ c.pose-mediapipe.pose", ("a b _ c", "pose-mediapipe.pose")),
        ("a b _ c.transcripts.json", ("a b _ c", "transcripts.json")),
        ("out..mp4", ("out.", "mp4")),
        ("out..transcripts.json", ("out.", "transcripts.json")),
        ("out..model_e4s-1.autosegmented_segments.json", ("out.", "model_e4s-1.autosegmented_segments.json")),
        ("key.something.else", ("key", "something.else")),
    ],
)
def test_split_key_and_suffix(name: str, expected: tuple[str, str]) -> None:
    assert split_key_and_suffix(name) == expected


@pytest.mark.parametrize("name", ["no_suffix", ".mp4"])
def test_split_key_and_suffix_rejects(name: str) -> None:
    with pytest.raises(ConversionError):
        split_key_and_suffix(name)


@pytest.mark.parametrize("suffix", ["pose-mediapipe.pose", "pose-dwpose.npz", "model_e1s-1.eaf", "x.file_name"])
def test_sidecar_columns_are_never_video_columns(suffix: str) -> None:
    column = sidecar_column(suffix)
    assert column.endswith("_path")
    assert not column.endswith("_file_name")


def test_folder_and_tar_inputs_give_same_metadata(tmp_path: Path) -> None:
    shard_dir = _make_shard_dir(tmp_path / "shard_00000-train")
    shard_tar = _tar_folder(shard_dir, tmp_path / "tars" / "shard_00000-train.tar")

    from_dir = _rows(_convert([shard_dir], tmp_path / "out_dir"))
    from_tar = _rows(_convert([shard_tar], tmp_path / "out_tar"))
    for rows in (from_dir, from_tar):
        for row in rows.values():
            row.pop("_metadata_dir")
    assert from_dir == from_tar


def test_layout_follows_subset_project_split(tmp_path: Path) -> None:
    output_dir = _convert([_make_repo(tmp_path)], tmp_path / "out")
    rows = _rows(output_dir)

    assert len(rows) == 4
    assert {(r["subset"], r["split"]) for r in rows.values()} == {("ase", "train"), ("ase", "test"), ("eth", "train")}
    for row in rows.values():
        expected_dir = output_dir / row["subset"] / row["project"] / row["split"] / row["shard"]
        assert row["_metadata_dir"] == expected_dir
        assert row["biblenlp_vrefs"] == [0, 1, 2]  # vref 0 (GEN 1:1) kept
        assert " " not in row["file_name"]
        assert (expected_dir / row["file_name"]).is_file()  # file_name is relative to its metadata.parquet
        assert (output_dir / row["pose_mediapipe_path"]).is_file()  # sidecars are relative to the repo root
    assert rows[KEY_WITHOUT_DWPOSE]["pose_dwpose_path"] is None
    assert (output_dir / rows[KEY_WITH_DWPOSE]["pose_dwpose_path"]).is_file()
    assert rows[KEY_WITH_DWPOSE]["project"] == PROJECT
    # a key ending in "." (eth cbs-050) keeps its mp4 instead of failing with "Sample has no .mp4"
    assert rows[KEY_ENDING_IN_DOT]["file_name"].endswith("_out.mp4")


def test_metadata_files_share_one_schema(tmp_path: Path) -> None:
    output_dir = _convert([_make_repo(tmp_path)], tmp_path / "out")
    schemas = {str(pq.read_schema(path)) for path in output_dir.rglob("metadata.parquet")}
    assert len(schemas) == 1  # pose_dwpose_path exists (as null) even where no sample has one


def test_shard_outside_repo_layout_uses_key_prefix(tmp_path: Path) -> None:
    output_dir = _convert([_make_shard_dir(tmp_path / "loose" / "some_shard")], tmp_path / "out")
    rows = _rows(output_dir)
    assert {(r["subset"], r["project"], r["split"]) for r in rows.values()} == {("ase", "default", "train")}


def test_duplicate_keys_keep_first_shard_and_are_reported(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    ase = repo / "ase" / PROJECT
    _tar_folder(_make_shard_dir(tmp_path / "staging" / "dup", (KEY_WITHOUT_DWPOSE,)), ase / "shard_00002-val.tar")

    output_dir = _convert([repo], tmp_path / "out")
    assert _rows(output_dir)[KEY_WITHOUT_DWPOSE]["split"] == "train"
    with (output_dir / "duplicates.csv").open(encoding="utf-8") as f:
        report = list(csv.DictReader(f))
    assert [(r["key"], r["kept_split"], r["dropped_split"]) for r in report] == [(KEY_WITHOUT_DWPOSE, "train", "val")]

    with pytest.raises(ConversionError, match="is in"):
        _convert([repo], tmp_path / "out_error", on_duplicate="error")


def test_readme_configs_list_only_existing_splits(tmp_path: Path) -> None:
    rows = list(_rows(_convert([_make_repo(tmp_path)], tmp_path / "out")).values())
    text = "\n".join(readme_configs(rows))
    assert text.startswith("configs:\n  - config_name: all\n    default: true")
    assert "  - config_name: ase\n" in text and "  - config_name: eth\n" in text
    assert f"  - config_name: {PROJECT}\n" in text
    assert "'*/*/test/*/metadata.parquet'" in text
    assert "'eth/*/test/" not in text  # eth has no test shard
    assert "  - config_name: default\n" not in text


def test_sample_without_video_raises(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shard"
    shard_dir.mkdir()
    (shard_dir / "ase_key.json").write_text("{}", encoding="utf-8")
    samples, _ = collect_samples([shard_dir])
    with pytest.raises(ConversionError):
        list(iter_rows(samples, tmp_path / "out", link=False))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to make a real mp4")
def test_load_dataset_reads_configs_and_splits(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("torchcodec")
    video = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x48:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    output_dir = _convert([_make_repo(tmp_path, video.read_bytes())], tmp_path / "out")

    cache = str(tmp_path / "hf_cache")  # the shared cache can hold a stale build of an earlier tmp dir
    everything = datasets.load_dataset(str(output_dir), cache_dir=cache)
    assert {name: len(split) for name, split in everything.items()} == {"train": 3, "test": 1}
    ase = datasets.load_dataset(str(output_dir), "ase", cache_dir=cache)
    assert {name: len(split) for name, split in ase.items()} == {"train": 2, "test": 1}
    eth = datasets.load_dataset(str(output_dir), "eth", split="train", cache_dir=cache)
    assert eth[0]["key"] == KEY_ENDING_IN_DOT

    ds = everything["train"]
    assert isinstance(ds.features["video"], datasets.Video)
    assert ds.features["pose_mediapipe_path"] == datasets.Value("string")
    stored = ds.cast_column("video", datasets.Video(decode=False))[0]["video"]
    assert stored["bytes"] is None  # video bytes stay out of Arrow
    assert ds[0]["video"].metadata.num_frames == 10


def test_upload_uses_existing_hfapi_methods(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest import mock

    import huggingface_hub

    from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import webdataset_to_videofolder

    # autospec: calling a method that does not exist in the installed huggingface_hub raises AttributeError
    api = mock.create_autospec(huggingface_hub.HfApi, instance=True)
    monkeypatch.setattr(webdataset_to_videofolder, "HfApi", mock.Mock(return_value=api))
    shard_dir = _make_shard_dir(tmp_path / "shard")
    monkeypatch.setattr(
        "sys.argv", ["prog", str(shard_dir), str(tmp_path / "out"), "--repo-id", "a/b", "--upload", "--public"]
    )

    webdataset_to_videofolder.main()

    assert [call[0] for call in api.method_calls] == ["create_repo", "update_repo_settings", "upload_folder"]
