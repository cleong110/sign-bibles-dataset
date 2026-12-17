import io
import json
import tarfile
from pathlib import Path

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import fetch_large_samples as fls
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder import collect_samples

SHARD = "ase/some_project/shard_00003-train.tar"
LONG_KEY = "ase_some_project_cbt-117-ase-3-passage _ john writes to the seven churches" + "x" * 80


def tar_bytes(members: dict[str, bytes], fmt: int = tarfile.PAX_FORMAT) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=fmt) as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def range_reader(data: bytes):
    return lambda start, length: data[start : start + length]


@pytest.mark.parametrize("fmt", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
def test_tar_members_gives_offsets_of_long_names(fmt):
    files = {f"{LONG_KEY}.mp4": b"video" * 100, f"{LONG_KEY}.json": b"{}", "ase_short.mp4": b"v"}
    data = tar_bytes(files, fmt)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = fls.tar_members(tar, SHARD)
    assert [m.name for m in members] == list(files)
    assert members[0].key == LONG_KEY
    for member in members:
        assert data[member.offset : member.offset + member.size] == files[member.name]


def test_shards_to_compare_skips_shards_of_the_same_size():
    full = [
        fls.RemoteShard("a/p/shard_00000-train.tar", "u0", 10_000_000),
        fls.RemoteShard("a/p/shard_00001-train.tar", "u1", 5_000_000_000),
        fls.RemoteShard("a/p/shard_00002-test.tar", "u2", 3_000_000_000),
    ]
    published = {"a/p/shard_00000-train.tar": 10_000_000 - 1024, "a/p/shard_00001-train.tar": 1_000_000}
    assert [s.path for s in fls.shards_to_compare(full, published)] == [
        "a/p/shard_00001-train.tar",
        "a/p/shard_00002-test.tar",
    ]


def test_missing_members_keeps_every_file_of_a_missing_sample():
    members = [
        fls.Member(SHARD, "k1", "k1.mp4", 0, 1),
        fls.Member(SHARD, "k1", "k1.json", 0, 1),
        fls.Member(SHARD, "k2", "k2.mp4", 0, 1),
        fls.Member(SHARD, "k2", "k2.transcripts.json", 0, 1),
    ]
    assert [m.name for m in fls.missing_members(members, {"k1"})] == ["k2.mp4", "k2.transcripts.json"]


def test_manifest_round_trip(tmp_path):
    members = [fls.Member(SHARD, LONG_KEY, f"{LONG_KEY}.mp4", 1536, 3_000_000_000)]
    fls.write_manifest(members, tmp_path / "manifest.csv")
    assert fls.read_manifest(tmp_path / "manifest.csv") == members


def test_fetch_member_resumes_and_skips_finished_files(tmp_path):
    payload = bytes(range(256)) * 40
    data = b"x" * 512 + payload
    member = fls.Member(SHARD, "ase_k", "ase_k.mp4", 512, len(payload))
    target = fls.destination(member, tmp_path)
    assert target == tmp_path / "webdataset/ase/some_project/shard_00003-train/ase_k.mp4"

    target.parent.mkdir(parents=True)
    target.with_name("ase_k.mp4.part").write_bytes(payload[:1000])
    calls = []

    def read(start, length):
        calls.append(start)
        return data[start : start + length]

    assert fls.fetch_member(member, read, tmp_path, chunk_bytes=4096) == target
    assert target.read_bytes() == payload
    assert calls[0] == 512 + 1000
    assert not target.with_name("ase_k.mp4.part").exists()

    calls.clear()
    fls.fetch_member(member, read, tmp_path)
    assert calls == []


def test_fetch_member_stops_when_the_server_returns_nothing(tmp_path):
    member = fls.Member(SHARD, "ase_k", "ase_k.mp4", 0, 10)
    with pytest.raises(OSError, match="No data"):
        fls.fetch_member(member, lambda start, length: b"", tmp_path)


def test_fetched_samples_are_read_by_the_converter_and_partials_skipped(tmp_path):
    files = {"ase_k.mp4": b"video", "ase_k.json": json.dumps({"total_frames": 1}).encode()}
    data = tar_bytes(files)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = fls.tar_members(tar, SHARD)
    for member in members:
        fls.fetch_member(member, range_reader(data), tmp_path)
    (fls.destination(members[0], tmp_path).parent / "ase_other.mp4.part").write_bytes(b"half")

    samples, duplicates = collect_samples([tmp_path / "webdataset"])
    assert list(samples) == ["ase_k"]
    assert not duplicates
    info = samples["ase_k"].shard
    assert (info.subset, info.project, info.split) == ("ase", "some_project", "train")
    assert set(samples["ase_k"].sources) == {"mp4", "json"}


def test_parse_box_folder_page():
    listing = {"items": [{"type": "file", "id": 7, "name": "a.tar", "itemSize": 9}], "pageCount": 1}
    html = "<script>Box.postStreamData = " + json.dumps({"/app-api/enduserapp/shared-folder": listing}) + ";\n</script>"
    assert fls.parse_box_folder_page(html) == listing
    with pytest.raises(ValueError, match="No Box folder data"):
        fls.parse_box_folder_page("<html></html>")


def test_box_shards_keeps_only_shard_paths(monkeypatch):
    files = [
        ("ase/p/shard_00000-train.tar", 1, 10),
        (".cache/huggingface/upload/ase/p/shard_00000-train.tar.metadata", 2, 1),
        ("README.md", 3, 5),
    ]
    monkeypatch.setattr(fls, "box_shared_files", lambda *args: files)
    shards = fls.box_shards("abc")
    assert [s.path for s in shards] == ["ase/p/shard_00000-train.tar"]
    assert shards[0].url.endswith("shared_name=abc&file_id=f_1")


def test_cli_with_a_manifest_downloads_without_comparing(monkeypatch, tmp_path):
    payload = b"m" * 3000
    data = b"\0" * 512 + payload
    member = fls.Member(SHARD, "ase_k", "ase_k.mp4", 512, len(payload))
    fls.write_manifest([member], tmp_path / "in.csv")
    monkeypatch.setattr(fls, "box_shards", lambda *args: [fls.RemoteShard(SHARD, "https://box/1", len(data))])
    monkeypatch.setattr(fls, "hub_shard_sizes", lambda *args: pytest.fail("should not compare"))

    class FakeRemote:
        def __init__(self, url):
            assert url == "https://box/1"
            self.read_range = range_reader(data)

    monkeypatch.setattr(fls, "HttpRangeFile", FakeRemote)
    fls.main([str(tmp_path / "out"), "--box-shared-name", "abc", "--manifest", str(tmp_path / "in.csv")])
    assert fls.destination(member, tmp_path / "out").read_bytes() == payload


def test_fetch_members_resolves_again_after_an_error(monkeypatch, tmp_path):
    payload = b"p" * 5000
    member = fls.Member(SHARD, "ase_k", "ase_k.mp4", 0, len(payload))
    opened = []

    class FlakyRemote:
        def __init__(self, url):
            opened.append(url)
            first = len(opened) == 1

            def read(start, length):
                if first and start >= 2048:
                    raise OSError("expired")
                return payload[start : start + length]

            self.read_range = read

    monkeypatch.setattr(fls, "HttpRangeFile", FlakyRemote)
    monkeypatch.setattr(fls, "CHUNK_BYTES", 1024)
    fls.fetch_members([member], {SHARD: "u"}, tmp_path, workers=1)
    assert len(opened) == 2
    assert fls.destination(member, tmp_path).read_bytes() == payload


def test_destination_keeps_names_with_spaces(tmp_path):
    member = fls.Member(SHARD, "k", "dir/ase_k _ title.mp4", 0, 1)
    assert fls.destination(member, tmp_path).name == "ase_k _ title.mp4"
    assert isinstance(fls.destination(member, tmp_path), Path)
