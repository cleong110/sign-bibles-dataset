r"""
Fetch the samples that the published WebDataset dropped for being too large (BibleNLP issue 22).

``prepare_webdataset.py --remove-large-files`` skips every sample with a file over
``PYARROW_MAX_BYTES`` (2**31 - 2 bytes), because the Hub's WebDataset loader can't
hold one in an Arrow array. A full build that keeps those samples was shared on Box
(see BibleNLP issue 22). It has the same subset/project/shard layout as the Hub repo.

This tool compares the two, shard by shard, and downloads only the samples that are
missing from the Hub, with HTTP range requests, so the ~2.3 TB that are already on
the Hub are not fetched again. Each sample's files are written in the layout
``webdataset_to_videofolder`` reads as an extracted shard::

    <output>/webdataset/<subset>/<project>/shard_NNNNN-<split>/<key>.<suffix>

with the list of files in ``<output>/manifest.csv``. Once every file is in place (a
file still downloading is a ``.part`` file, which the converter skips), convert the
Hub shards and this folder together::

    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder \
        hub_webdataset/ large_samples/webdataset/ videofolder_out --repo-id <new repo>

A sample counts as missing when its key is not in the Hub copy of the same shard.

Usage:
    # list what is missing (manifest.csv) without downloading
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.fetch_large_samples \
        large_samples/ --box-shared-name c57vstfv3nz934fcw88k46ndrdfux9d4 --dry-run
    # then download, resumable
    python -m ... large_samples/ --box-shared-name c57vstfv3nz934fcw88k46ndrdfux9d4
"""

import argparse
import csv
import json
import logging
import re
import tarfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import requests

from sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata import (
    HUB_REPO,
    HttpRangeFile,
    open_remote_tar,
    shard_url,
)

logger = logging.getLogger(__name__)

BOX_HOST = "udayton.app.box.com"
BOX_PAGE_DATA = re.compile(r"Box\.postStreamData = (\{.*?\});\s*</script>", re.S)
SHARD_PATH = re.compile(r"^[^/]+/[^/]+/shard_\d+-[A-Za-z]+\.tar$")
CHUNK_BYTES = 64 * 2**20
MANIFEST_COLUMNS = ["shard", "key", "name", "offset", "size"]


@dataclass(frozen=True)
class RemoteShard:
    """A ``<subset>/<project>/shard_NNNNN-<split>.tar`` file on a web server."""

    path: str
    url: str
    size: int


@dataclass(frozen=True)
class Member:
    """A file inside a shard: where its bytes start and how many there are."""

    shard: str
    key: str
    name: str
    offset: int
    size: int


def sample_key(name: str) -> str:
    """WebDataset key of a member name: the basename up to its first dot."""
    return PurePosixPath(name).name.partition(".")[0]


# --- Box shared folders -----------------------------------------------------------------


def parse_box_folder_page(html: str) -> dict:
    """The folder listing a Box shared-folder web page embeds as JSON."""
    match = BOX_PAGE_DATA.search(html)
    if match is None:
        raise ValueError("No Box folder data in the page (is the link a public shared folder?)")
    return json.loads(match.group(1))["/app-api/enduserapp/shared-folder"]


def box_shared_files(
    shared_name: str,
    host: str = BOX_HOST,
    session: requests.Session | None = None,
    skip_folders: frozenset[str] = frozenset({".cache"}),
) -> list[tuple[str, int, int]]:
    """
    ``(path, file_id, size)`` of every file under a public Box shared folder, recursively.

    Folders named in ``skip_folders`` are not entered (the Box copy's ``.cache`` holds ~3,300
    upload lock files, which take minutes to list).
    """
    session = session or requests.Session()
    base = f"https://{host}/s/{shared_name}"
    files: list[tuple[str, int, int]] = []

    def walk(folder_url: str, prefix: str) -> None:
        page = 1
        while True:
            response = session.get(folder_url, params={"page": page}, timeout=60)
            response.raise_for_status()
            data = parse_box_folder_page(response.text)
            for item in data["items"]:
                path = f"{prefix}{item['name']}"
                if item["type"] == "folder" and item["name"] in skip_folders:
                    continue
                if item["type"] == "folder":
                    walk(f"{base}/folder/{item['id']}", f"{path}/")
                else:
                    files.append((path, int(item["id"]), int(item["itemSize"])))
            if page >= int(data.get("pageCount", 1)):
                return
            page += 1

    walk(base, "")
    return files


def box_download_url(shared_name: str, file_id: int, host: str = BOX_HOST) -> str:
    """URL that downloads one file of a public shared folder (redirects to a short-lived URL)."""
    return f"https://{host}/index.php?rm=box_download_shared_file&shared_name={shared_name}&file_id=f_{file_id}"


def box_shards(shared_name: str, host: str = BOX_HOST, session: requests.Session | None = None) -> list[RemoteShard]:
    """The ``.tar`` shards of a Box copy of the WebDataset repo (the shared folder is the repo root)."""
    shards = []
    for path, file_id, size in box_shared_files(shared_name, host, session):
        if SHARD_PATH.match(path):
            shards.append(RemoteShard(path, box_download_url(shared_name, file_id, host), size))
    return sorted(shards, key=lambda shard: shard.path)


# --- Hub --------------------------------------------------------------------------------


def hub_shard_sizes(repo: str = HUB_REPO) -> dict[str, int]:
    """Size in bytes of each ``.tar`` shard of a Hub dataset repo."""
    from huggingface_hub import HfApi

    entries = HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
    return {entry.path: entry.size for entry in entries if entry.path.endswith(".tar") and hasattr(entry, "size")}


# --- Comparing --------------------------------------------------------------------------


def tar_members(tar: tarfile.TarFile, shard: str) -> list[Member]:
    """Regular files of an open tar, with their data offsets (pax and GNU long names handled)."""
    return [
        Member(shard, sample_key(info.name), info.name, info.offset_data, info.size) for info in tar if info.isfile()
    ]


def shards_to_compare(
    full: Iterable[RemoteShard], published: dict[str, int], tolerance: int = 64 * 1024
) -> list[RemoteShard]:
    """
    Shards of the full build that may hold samples the published repo lacks.

    A shard is skipped when the published copy has the same size give or take
    ``tolerance`` (tar padding and header differences), since a dropped sample means
    at least one file over 2 GB.
    """
    return [shard for shard in full if shard.size - published.get(shard.path, 0) > tolerance]


def missing_members(full: Iterable[Member], published_keys: set[str]) -> list[Member]:
    """Members of samples whose key is not in the published repo at all."""
    return [member for member in full if member.key not in published_keys]


def read_manifest(path: Path) -> list[Member]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Member(row["shard"], row["key"], row["name"], int(row["offset"]), int(row["size"]))
            for row in csv.DictReader(handle)
        ]


def write_manifest(members: Sequence[Member], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for member in members:
            writer.writerow({column: getattr(member, column) for column in MANIFEST_COLUMNS})


def missing_in_shard(shard: RemoteShard, published: dict[str, int], repo: str = HUB_REPO) -> list[Member]:
    """Members of ``shard`` whose sample is not in the published copy of the same shard."""
    with open_remote_tar(shard.url) as tar:
        found = tar_members(tar, shard.path)
    keys: set[str] = set()
    if published.get(shard.path):
        with open_remote_tar(shard_url(shard.path, repo)) as tar:
            keys = {member.key for member in tar_members(tar, shard.path)}
    logger.info("%s: %d missing file(s)", shard.path, len(found) - sum(m.key in keys for m in found))
    return missing_members(found, keys)


# --- Downloading ------------------------------------------------------------------------


def destination(member: Member, output_dir: Path) -> Path:
    """``<output>/webdataset/<subset>/<project>/shard_NNNNN-<split>/<basename>``: an extracted shard folder."""
    shard = PurePosixPath(member.shard)
    return output_dir.joinpath(
        "webdataset", *shard.parent.parts, shard.name.removesuffix(".tar"), PurePosixPath(member.name).name
    )


def fetch_member(
    member: Member, read_range: Callable[[int, int], bytes], output_dir: Path, chunk_bytes: int | None = None
) -> Path:
    """
    Copy one member's bytes to its destination, resuming a partial ``.part`` file.

    A destination that already has the member's size is left alone.
    """
    chunk_bytes = chunk_bytes or CHUNK_BYTES
    target = destination(member, output_dir)
    if target.exists() and target.stat().st_size == member.size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    done = partial.stat().st_size if partial.exists() else 0
    if done > member.size:
        partial.unlink()
        done = 0
    with partial.open("ab") as handle:
        while done < member.size:
            data = read_range(member.offset + done, min(chunk_bytes, member.size - done))
            if not data:
                raise OSError(f"No data at byte {done} of {member.name} in {member.shard}")
            handle.write(data)
            done += len(data)
    if partial.stat().st_size != member.size:
        raise OSError(f"{partial} has {partial.stat().st_size} bytes, expected {member.size}")
    partial.replace(target)
    return target


def fetch_members(
    members: Sequence[Member], urls: dict[str, str], output_dir: Path, workers: int = 4, retries: int = 5
) -> None:
    """Download members, one remote file per shard, ``workers`` shards at a time."""
    by_shard: dict[str, list[Member]] = {}
    for member in members:
        by_shard.setdefault(member.shard, []).append(member)

    def fetch_shard(shard: str) -> None:
        # HttpRangeFile resolves the redirect once, and Box's short-lived URL can expire
        # during a long shard, so resolve again and resume after an HTTP error
        for attempt in range(retries + 1):
            try:
                remote = HttpRangeFile(urls[shard])
                for member in by_shard[shard]:
                    path = fetch_member(member, remote.read_range, output_dir)
                    logger.info("%s (%.2f GB)", path, member.size / 1e9)
                return
            except (requests.RequestException, OSError) as error:
                if attempt == retries:
                    raise
                logger.warning("%s: %s; resuming (%d/%d)", shard, error, attempt + 1, retries)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(fetch_shard, sorted(by_shard)):
            pass


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("output_dir", type=Path, help="Where the missing samples (and manifest.csv) go")
    parser.add_argument("--box-shared-name", required=True, help="The id at the end of the Box shared-folder link")
    parser.add_argument("--box-host", default=BOX_HOST)
    parser.add_argument("--repo", default=HUB_REPO, help="Published WebDataset repo on the Hub")
    parser.add_argument("--subsets", nargs="*", help="Only these language subsets (default: all)")
    parser.add_argument("--manifest", type=Path, help="Reuse a manifest.csv instead of comparing again")
    parser.add_argument("--dry-run", action="store_true", help="Write manifest.csv only")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    full = box_shards(args.box_shared_name, args.box_host)
    if args.subsets:
        full = [shard for shard in full if shard.path.split("/", 1)[0] in set(args.subsets)]
    urls = {shard.path: shard.url for shard in full}

    if args.manifest:
        members = read_manifest(args.manifest)
    else:
        published = hub_shard_sizes(args.repo)
        candidates = shards_to_compare(full, published)
        logger.info("%d of %d shards are larger than on the Hub; reading their headers", len(candidates), len(full))
        with ThreadPoolExecutor(args.workers) as pool:
            found = pool.map(lambda shard: missing_in_shard(shard, published, args.repo), candidates)
            members = [member for shard_members in found for member in shard_members]
        write_manifest(members, args.output_dir / "manifest.csv")

    samples = {(member.shard, member.key) for member in members}
    total = sum(member.size for member in members)
    logger.info("%d missing sample(s), %d file(s), %.1f GB", len(samples), len(members), total / 1e9)
    if args.dry_run:
        return
    fetch_members(members, urls, args.output_dir, workers=args.workers)


if __name__ == "__main__":
    main()
