"""Tests for building the VideoFolder repo a batch of shards at a time."""

import csv
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import fetch_large_samples as fls
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import videofolder_incremental as vi
from sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata import shard_url

PROJECT = "chronological_bible_translation_in_american_sign_language"
ASE = f"ase/{PROJECT}"
ETH = "eth/chronological_bible_translation_in_ethiopian_sign_language"
KEY_ENDING_IN_DOT = "eth_cbs_cbs-050-eth-5-dialogue _ jesus calms the storm."
# makes the Box shard larger than its Hub copy by more than fls.shards_to_compare tolerates
LARGE_PADDING = b"\0" * 100_000
TRANSCRIPTS = json.dumps([{"start_frame": 0, "end_frame": 5, "biblenlp-vref": [0, 1]}])


def sample(key: str, video: bytes, dwpose: bool = False) -> dict[str, bytes]:
    files = {
        f"{key}.mp4": video,
        f"{key}.json": json.dumps({"total_frames": 10}).encode(),
        f"{key}.transcripts.json": TRANSCRIPTS.encode(),
        f"{key}.pose-mediapipe.pose": b"pose",
    }
    if dwpose:
        files[f"{key}.pose-dwpose.npz"] = b"npz"
    return files


def tar_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def members(shard: str, data: bytes) -> list[fls.Member]:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        found = fls.tar_members(tar, shard)
    return [fls.Member(m.shard, vi.split_key_and_suffix(m.name)[0], m.name, m.offset, m.size) for m in found]


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """
    A Hub repo and its Box copy, served from memory.

    ase train 00000: Hub has a1; Box also has a2 (the "large" sample the Hub dropped).
    ase test 00001: Hub has a3 and a repeat of a1 (dropped as a duplicate).
    ase train 00002: only on Box (empty on the Hub), with a4.
    eth train 00000: Hub only, a key that ends in ".".
    """
    video = b"not a real video"
    if shutil.which("ffmpeg"):
        tiny = tmp_path / "tiny.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=10",
             "-pix_fmt", "yuv420p", str(tiny)],
            check=True,
        )  # fmt: skip
        video = tiny.read_bytes()
    a1, a2, a3, a4 = (f"ase_cbt_cbt-00{i}-ase-3-passage _ story {i}" for i in range(1, 5))
    hub = {
        f"{ASE}/shard_00000-train.tar": tar_bytes(sample(a1, video)),
        f"{ASE}/shard_00001-test.tar": tar_bytes(sample(a3, video) | sample(a1, video)),
        f"{ASE}/shard_00002-train.tar": tar_bytes({}),
        f"{ETH}/shard_00000-train.tar": tar_bytes(sample(KEY_ENDING_IN_DOT, video)),
    }
    box = {
        f"{ASE}/shard_00000-train.tar": tar_bytes(sample(a1, video) | sample(a2, video + LARGE_PADDING, dwpose=True)),
        f"{ASE}/shard_00002-train.tar": tar_bytes(sample(a4, video + LARGE_PADDING)),
    }
    urls = {shard_url(path): data for path, data in hub.items()}
    urls |= {f"https://box/{path}": data for path, data in box.items()}

    class FakeRemote:
        def __init__(self, url):
            data = urls[url]
            self.read_range = lambda start, length: data[start : start + length]

    monkeypatch.setattr(fls, "HttpRangeFile", FakeRemote)
    monkeypatch.setattr(
        fls, "box_shards", lambda *args: [fls.RemoteShard(p, f"https://box/{p}", len(d)) for p, d in box.items()]
    )
    monkeypatch.setattr(fls, "hub_shard_sizes", lambda *args: {p: len(d) for p, d in hub.items()})

    def read_members(url, shard):
        return members(shard, urls[url])

    monkeypatch.setattr(vi, "read_members", read_members)
    return {"hub": hub, "box": box, "keys": (a1, a2, a3, a4), "video": video}


def test_shard_layout():
    assert vi.shard_layout(f"{ASE}/shard_00012-val.tar") == {"subset": "ase", "project": PROJECT, "split": "val"}
    with pytest.raises(ValueError):
        vi.shard_layout("ase/shard_00012-val.tar")


def test_plan_takes_missing_samples_from_box_and_drops_repeats(remote, tmp_path):
    a1, a2, _a3, a4 = remote["keys"]
    plan = vi.make_plan(tmp_path / "work", "abc", workers=2)
    samples = plan.drop_duplicates(["shard", "key"]).set_index(["shard", "key"])
    assert samples.loc[(f"{ASE}/shard_00000-train.tar", a1), "source"] == "hub"
    assert samples.loc[(f"{ASE}/shard_00000-train.tar", a2), "source"] == "box"
    assert samples.loc[(f"{ASE}/shard_00002-train.tar", a4), "source"] == "box"
    assert not samples.loc[(f"{ASE}/shard_00001-test.tar", a1), "keep"]
    assert samples["keep"].sum() == 5

    info = json.loads((tmp_path / "work" / "plan.json").read_text())
    assert info["sidecar_columns"] == ["pose_dwpose_path", "pose_mediapipe_path"]
    assert set(info["box_urls"]) == set(remote["box"])
    with (tmp_path / "work" / "duplicates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["key"], r["kept_split"], r["dropped_split"]) for r in rows] == [(a1, "train", "test")]


def test_batches_group_by_size_and_skip_done():
    plan = vi.pd.DataFrame(
        {
            "shard": ["a", "a", "b", "c", "d"],
            "size": [5, 5, 3, 20, 1],
            "keep": [True, True, True, True, False],
        }
    )
    assert vi.batches(plan, set(), batch_bytes=10) == [["a"], ["b"], ["c"]]  # c alone is over budget
    assert vi.batches(plan, set(), batch_bytes=13) == [["a", "b"], ["c"]]
    assert vi.batches(plan, {"a"}, batch_bytes=100) == [["b", "c"]]


def test_run_one_batch_at_a_time_resumes_and_matches_one_shot(remote, tmp_path):
    work, out = tmp_path / "work", tmp_path / "repo"
    vi.make_plan(work, "abc", workers=2)
    assert vi.run(work, local_dir=out, batch_bytes=1, max_batches=1) == 1
    assert vi.read_done(work) == {f"{ASE}/shard_00000-train.tar"}
    with pytest.raises(RuntimeError, match="not done yet"):
        vi.finish(work, "test/repo", local_dir=out)
    assert vi.run(work, local_dir=out, batch_bytes=1) == 3
    assert vi.run(work, local_dir=out, batch_bytes=1) == 0
    vi.finish(work, "test/repo", local_dir=out)

    metadata = sorted(out.rglob("metadata.parquet"))
    assert [p.relative_to(out).parent.as_posix() for p in metadata] == [
        f"{ASE}/test/shard_00001",
        f"{ASE}/train/shard_00000",
        f"{ASE}/train/shard_00002",
        f"{ETH}/train/shard_00000",
    ]
    assert len({str(pq.read_schema(p)) for p in metadata}) == 1  # pose_dwpose_path everywhere
    rows = {r["key"]: r for p in metadata for r in pq.read_table(p).to_pylist()}
    a1, a2, a3, a4 = remote["keys"]
    assert set(rows) == {a1, a2, a3, a4, KEY_ENDING_IN_DOT}
    assert rows[a2]["video_size_bytes"] == len(remote["video"]) + len(LARGE_PADDING)
    assert (out / rows[a2]["pose_dwpose_path"]).read_bytes() == b"npz"
    assert rows[a1]["split"] == "train"
    assert not (work / "stage").exists()
    readme = (out / "README.md").read_text()
    assert "'ase/*/test/*/metadata.parquet'" in readme
    assert (out / "duplicates.csv").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to make a real mp4")
def test_incremental_repo_loads_with_datasets(remote, tmp_path):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("torchcodec")
    work, out = tmp_path / "work", tmp_path / "repo"
    vi.make_plan(work, "abc", workers=2)
    vi.run(work, local_dir=out, batch_bytes=1)
    vi.finish(work, "test/repo", local_dir=out)

    cache = str(tmp_path / "hf_cache")  # the shared cache can hold a stale build of an earlier tmp dir
    ase = datasets.load_dataset(str(out), "ase", cache_dir=cache)
    assert {name: len(split) for name, split in ase.items()} == {"train": 3, "test": 1}
    everything = datasets.load_dataset(str(out), split="train", cache_dir=cache)
    assert len(everything) == 4
    assert everything.features["pose_dwpose_path"] == datasets.Value("string")


def test_run_uploads_each_batch_then_marks_it_done(remote, tmp_path, monkeypatch):
    from unittest import mock

    import huggingface_hub

    api = mock.MagicMock()
    uploaded = []
    api.upload_folder.side_effect = lambda folder_path, **kwargs: uploaded.append(
        sorted(p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("metadata.parquet"))
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: api)
    work = tmp_path / "work"
    vi.make_plan(work, "abc", workers=2)
    vi.run(work, target_repo="me/repo", batch_bytes=10**12)
    api.create_repo.assert_called_once_with("me/repo", repo_type="dataset", private=True, exist_ok=True)
    assert len(uploaded) == 1 and len(uploaded[0]) == 4
    assert not (work / "batch").exists()

    api.upload_folder.side_effect = None
    vi.finish(work, "me/repo")
    assert api.upload_folder.call_args.kwargs["folder_path"] == str(work / "final")
