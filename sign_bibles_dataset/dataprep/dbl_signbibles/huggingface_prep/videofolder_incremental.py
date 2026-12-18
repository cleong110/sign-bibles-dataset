r"""
Build the full VideoFolder repo a few shards at a time, with little disk (BibleNLP issue 22).

The full dataset is ~2.8 TB: the published WebDataset on the Hub (~2.3 TB) plus the samples it
dropped for having a file over 2 GB, which only the Box copy has (~0.5 TB). This tool never holds
more than one batch of shards (default 30 GB, at least the largest shard, ~31 GB) on disk:

1. ``plan``: read the tar headers of every Hub shard and of the Box shards that are larger than
   their Hub copy. Decide up front which files to take from where (Hub first, Box only for the
   missing samples), which repeated keys to drop (first shard in sorted path order wins, as in
   ``webdataset_to_videofolder``), and the sidecar columns of the whole repo. Writes
   ``plan.parquet``, ``plan.json`` and ``duplicates.csv`` to the work folder. Reads headers
   only, so it takes minutes, and it can be rerun.
2. ``run``: for each batch of shards not yet in ``done.txt``, download the planned files with
   range requests (a cut download resumes), convert them with ``webdataset_to_videofolder``
   (recomputing references and transcripts, unless ``--keep-hub-refs``; changes go to
   ``rederived_changes.csv`` in the work folder), upload the batch as one commit, add its shards
   to ``done.txt`` and delete it. Stop it at any
   time; the next ``run`` continues with the next batch.
3. ``finish``: upload ``README.md`` (configs for every subset, project and split in the plan),
   ``duplicates.csv`` and ``rederived_changes.csv``.

With ``--local-dir`` instead of uploading, ``run`` and ``finish`` write the repo there (for tests,
or for a machine that has the space).

Usage:
    M=sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.videofolder_incremental
    python -m $M plan work/ --box-shared-name c57vstfv3nz934fcw88k46ndrdfux9d4
    python -m $M run work/ --target-repo bible-nlp/sign-bibles-videofolder   # repeat until done
    python -m $M finish work/ --target-repo bible-nlp/sign-bibles-videofolder
"""

import argparse
import csv
import json
import logging
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pandas as pd

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import fetch_large_samples as fls
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.rederive import Rederiver
from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder import (
    METADATA_SUFFIX,
    SHARD_NAME,
    TRANSCRIPTS_SUFFIX,
    VIDEO_SUFFIX,
    add_rederive_arguments,
    collect_samples,
    iter_rows,
    rederiver_from_args,
    safe_name,
    sidecar_column,
    split_key_and_suffix,
    write_metadata,
    write_readme,
)
from sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata import HUB_REPO, open_remote_tar, shard_url

logger = logging.getLogger(__name__)

PLAN_COLUMNS = ["shard", "key", "name", "offset", "size", "source", "keep"]
DEFAULT_BATCH_GB = 30.0
CHANGES_NAME = "rederived_changes.csv"


# --- plan -------------------------------------------------------------------------------


def shard_layout(shard: str) -> dict[str, str]:
    """``subset``, ``project`` and ``split`` of ``<subset>/<project>/shard_NNNNN-<split>.tar``."""
    path = PurePosixPath(shard)
    match = SHARD_NAME.match(path.name.removesuffix(".tar"))
    if match is None or len(path.parts) != 3:
        raise ValueError(f"Not a <subset>/<project>/shard_NNNNN-<split>.tar path: {shard}")
    return {"subset": safe_name(path.parts[0]), "project": safe_name(path.parts[1]), "split": match["split"]}


def plan_rows(hub: dict[str, list[fls.Member]], box: dict[str, list[fls.Member]]) -> pd.DataFrame:
    """
    Which file comes from where, and which samples to keep.

    ``hub`` and ``box`` map a shard path to its members (``box`` only for shards worth comparing).
    A sample comes from the Hub when the Hub's copy of the shard has its key, else from Box. A key
    already taken from an earlier shard (sorted path order) is planned with ``keep=False``.
    """
    rows = []
    for shard in sorted(set(hub) | set(box)):
        hub_keys = {member.key for member in hub.get(shard, [])}
        for member in hub.get(shard, []):
            rows.append((shard, member.key, member.name, member.offset, member.size, "hub"))
        for member in box.get(shard, []):
            if member.key not in hub_keys:
                rows.append((shard, member.key, member.name, member.offset, member.size, "box"))
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS[:-1])
    first_shard = plan.groupby("key", sort=False)["shard"].transform("min")
    plan["keep"] = plan["shard"] == first_shard
    return plan


def duplicate_rows(plan: pd.DataFrame) -> list[dict[str, str]]:
    """``duplicates.csv`` rows, in the format ``webdataset_to_videofolder`` writes."""
    samples = plan.drop_duplicates(["shard", "key"])
    kept = samples[samples["keep"]].set_index("key")["shard"]
    rows = []
    for _, sample in samples[~samples["keep"]].sort_values(["shard", "key"]).iterrows():
        kept_shard = kept[sample["key"]]
        rows.append(
            {
                "key": sample["key"],
                "kept_shard": kept_shard,
                "kept_split": shard_layout(kept_shard)["split"],
                "dropped_shard": sample["shard"],
                "dropped_split": shard_layout(sample["shard"])["split"],
            }
        )
    return rows


def sidecar_columns(names: Iterable[str]) -> list[str]:
    """Every sidecar column the planned files give, so all metadata files share one schema."""
    columns = set()
    for name in names:
        _, suffix = split_key_and_suffix(name)
        if suffix not in {VIDEO_SUFFIX, METADATA_SUFFIX, TRANSCRIPTS_SUFFIX}:
            columns.add(sidecar_column(suffix))
    return sorted(columns)


def read_members(url: str, shard: str) -> list[fls.Member]:
    """A remote shard's members, keyed the way the converter keys them (known suffixes from the end)."""
    with open_remote_tar(url) as tar:
        members = fls.tar_members(tar, shard)
    return [fls.Member(m.shard, split_key_and_suffix(m.name)[0], m.name, m.offset, m.size) for m in members]


def make_plan(
    work_dir: Path, box_shared_name: str, repo: str = HUB_REPO, subsets: Sequence[str] = (), workers: int = 16
) -> pd.DataFrame:
    """Compare the Hub repo and the Box copy and write ``plan.parquet``, ``plan.json`` and ``duplicates.csv``."""
    box_shards = {shard.path: shard for shard in fls.box_shards(box_shared_name)}
    hub_sizes = fls.hub_shard_sizes(repo)
    if subsets:
        keep = tuple(f"{subset}/" for subset in subsets)
        box_shards = {path: shard for path, shard in box_shards.items() if path.startswith(keep)}
        hub_sizes = {path: size for path, size in hub_sizes.items() if path.startswith(keep)}
    compare = {shard.path for shard in fls.shards_to_compare(box_shards.values(), hub_sizes)}
    logger.info("%d Hub shards; %d of %d Box shards to compare", len(hub_sizes), len(compare), len(box_shards))

    def read(job: tuple[str, str]) -> tuple[str, str, list[fls.Member]]:
        source, shard = job
        url = shard_url(shard, repo) if source == "hub" else box_shards[shard].url
        return source, shard, read_members(url, shard)

    jobs = [("hub", shard) for shard, size in hub_sizes.items() if size > 0] + [("box", s) for s in sorted(compare)]
    hub: dict[str, list[fls.Member]] = {}
    box: dict[str, list[fls.Member]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for source, shard, members in pool.map(read, jobs):
            (hub if source == "hub" else box)[shard] = members
    plan = plan_rows(hub, box)

    work_dir.mkdir(parents=True, exist_ok=True)
    plan.to_parquet(work_dir / "plan.parquet", index=False)
    kept = plan[plan["keep"]]
    info = {
        "repo": repo,
        "box_urls": {shard: box_shards[shard].url for shard in sorted(compare)},
        "sidecar_columns": sidecar_columns(kept["name"]),
        "layout": sorted({json.dumps(shard_layout(shard), sort_keys=True) for shard in kept["shard"].unique()}),
    }
    (work_dir / "plan.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    with (work_dir / "duplicates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, ["key", "kept_shard", "kept_split", "dropped_shard", "dropped_split"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(duplicate_rows(plan))
    samples = kept.drop_duplicates(["shard", "key"])
    logger.info(
        "Plan: %d shards, %d samples (%d from Box), %.1f GB; %d duplicate samples dropped",
        kept["shard"].nunique(),
        len(samples),
        (samples["source"] == "box").sum(),
        kept["size"].sum() / 1e9,
        (~plan.drop_duplicates(["shard", "key"])["keep"]).sum(),
    )
    return plan


# --- run --------------------------------------------------------------------------------


def read_done(work_dir: Path) -> set[str]:
    path = work_dir / "done.txt"
    return set(path.read_text(encoding="utf-8").split("\n")) - {""} if path.exists() else set()


def batches(plan: pd.DataFrame, done: set[str], batch_bytes: int) -> list[list[str]]:
    """
    Shards not done, in path order, grouped so that a group stays within ``batch_bytes``.

    A shard larger than ``batch_bytes`` is a group of its own, so the disk needed is the larger of
    ``batch_bytes`` and the largest shard (ASL expanded shard_00047, 30.6 GB).
    """
    sizes = plan[plan["keep"]].groupby("shard")["size"].sum()
    groups: list[list[str]] = []
    current: list[str] = []
    total = 0
    for shard, size in sizes.items():
        if shard in done:
            continue
        if current and total + size > batch_bytes:
            groups.append(current)
            current, total = [], 0
        current.append(shard)
        total += size
    if current:
        groups.append(current)
    return groups


def fetch_batch(plan: pd.DataFrame, shards: list[str], info: dict, stage: Path, workers: int = 4) -> None:
    """Download the kept files of ``shards`` into ``stage/webdataset/...`` (extracted-shard folders)."""
    rows = plan[plan["keep"] & plan["shard"].isin(shards)]
    members = [fls.Member(r.shard, r.key, r.name, int(r.offset), int(r.size)) for r in rows.itertuples(index=False)]
    sources = list(rows["source"])
    urls = {}
    for member, source in zip(members, sources, strict=True):
        urls[(member.shard, source)] = (
            shard_url(member.shard, info["repo"]) if source == "hub" else info["box_urls"][member.shard]
        )
    for source in ("hub", "box"):
        chosen = [m for m, s in zip(members, sources, strict=True) if s == source]
        if chosen:
            fls.fetch_members(
                chosen, {shard: url for (shard, s), url in urls.items() if s == source}, stage, workers=workers
            )


def convert_batch(stage: Path, output_dir: Path, info: dict, rederive: Rederiver | None = None) -> int:
    """Convert a fetched batch; returns the number of samples."""
    samples, _ = collect_samples([stage / "webdataset"], on_duplicate="error")  # the plan dropped repeats
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(iter_rows(samples, output_dir, link=True, rederive=rederive))
    write_metadata(rows, output_dir, sidecar_columns=info["sidecar_columns"])
    return len(rows)


def append_changes(path: Path, changes: list[dict[str, object]]) -> None:
    """Add a batch's re-derived changes to the work folder's running ``rederived_changes.csv``."""
    if not changes:
        return
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(changes[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(sorted(changes, key=lambda change: str(change["key"])))


def run(
    work_dir: Path,
    target_repo: str | None = None,
    local_dir: Path | None = None,
    batch_bytes: int = int(DEFAULT_BATCH_GB * 1e9),
    max_batches: int | None = None,
    public: bool = False,
    token: str | None = None,
    workers: int = 4,
    rederive: Rederiver | None = None,
) -> int:
    """Process batches until done (or ``max_batches``); returns the number of batches done now."""
    if (target_repo is None) == (local_dir is None):
        raise ValueError("Give exactly one of target_repo and local_dir")
    plan = pd.read_parquet(work_dir / "plan.parquet")
    info = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    todo = batches(plan, read_done(work_dir), batch_bytes)
    logger.info("%d batch(es) to do", len(todo))
    api = None
    if target_repo is not None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(target_repo, repo_type="dataset", private=not public, exist_ok=True)

    count = 0
    for shards in todo[:max_batches]:
        stage, batch_out = work_dir / "stage", work_dir / "batch"
        shutil.rmtree(batch_out, ignore_errors=True)  # a half-converted batch; the stage resumes
        fetch_batch(plan, shards, info, stage, workers=workers)
        samples = convert_batch(stage, local_dir or batch_out, info, rederive)
        if api is not None:
            api.upload_folder(
                folder_path=str(batch_out),
                repo_id=target_repo,
                repo_type="dataset",
                commit_message=f"Add {len(shards)} shard(s): {shards[0]} .. {shards[-1]}",
            )
        if rederive is not None:
            append_changes(work_dir / CHANGES_NAME, rederive.changes)
            rederive.changes.clear()
        with (work_dir / "done.txt").open("a", encoding="utf-8") as handle:
            handle.write("".join(f"{shard}\n" for shard in shards))
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(batch_out, ignore_errors=True)
        count += 1
        logger.info("Done: %d shard(s), %d sample(s), %s .. %s", len(shards), samples, shards[0], shards[-1])
    return count


def write_deduplicated_changes(source: Path, destination: Path) -> None:
    """
    Copy the running ``rederived_changes.csv``, one row per key (the last one), sorted by key.

    A batch that was uploaded but stopped before ``done.txt`` was written is converted again by the
    next ``run``, which appends its changes a second time.
    """
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = {row["key"]: row for row in reader}
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def finish(work_dir: Path, target_repo: str, local_dir: Path | None = None, token: str | None = None) -> Path:
    """Write README.md and duplicates.csv for the whole plan (and upload them unless ``local_dir``)."""
    info = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    plan = pd.read_parquet(work_dir / "plan.parquet", columns=["shard", "keep"])
    missing = set(plan.loc[plan["keep"], "shard"]) - read_done(work_dir)
    if missing:
        raise RuntimeError(f"{len(missing)} shard(s) not done yet, e.g. {sorted(missing)[0]}; run again first")
    out = local_dir or work_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    write_readme(out, target_repo, [json.loads(entry) for entry in info["layout"]])
    shutil.copy(work_dir / "duplicates.csv", out / "duplicates.csv")
    if (work_dir / CHANGES_NAME).is_file():
        write_deduplicated_changes(work_dir / CHANGES_NAME, out / CHANGES_NAME)
    if local_dir is None:
        from huggingface_hub import HfApi

        HfApi(token=token).upload_folder(
            folder_path=str(out),
            repo_id=target_repo,
            repo_type="dataset",
            commit_message="Add README.md, duplicates.csv and rederived_changes.csv",
        )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan_cmd = commands.add_parser("plan", help="Compare the Hub and Box shards and write the plan")
    plan_cmd.add_argument("work_dir", type=Path)
    plan_cmd.add_argument("--box-shared-name", required=True)
    plan_cmd.add_argument("--repo", default=HUB_REPO, help="Published WebDataset repo")
    plan_cmd.add_argument("--subsets", nargs="*", default=[])
    plan_cmd.add_argument("--workers", type=int, default=16)
    for name in ("run", "finish"):
        command = commands.add_parser(name)
        command.add_argument("work_dir", type=Path)
        command.add_argument("--target-repo", help="New VideoFolder dataset repo")
        command.add_argument("--local-dir", type=Path, help="Write the repo here instead of uploading")
        command.add_argument("--token", default=None, help="HF token (default: cached login or HF_TOKEN)")
    run_cmd = commands.choices["run"]
    run_cmd.add_argument("--batch-gb", type=float, default=DEFAULT_BATCH_GB, help="Shards per upload, by size")
    run_cmd.add_argument("--max-batches", type=int, help="Stop after this many batches")
    run_cmd.add_argument("--public", action="store_true", help="Create the repo as public (default: private)")
    run_cmd.add_argument("--workers", type=int, default=4, help="Shards downloaded at once")
    add_rederive_arguments(run_cmd)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "plan":
        make_plan(args.work_dir, args.box_shared_name, args.repo, args.subsets, args.workers)
    elif args.command == "run":
        run(
            args.work_dir,
            args.target_repo,
            args.local_dir,
            int(args.batch_gb * 1e9),
            args.max_batches,
            args.public,
            args.token,
            args.workers,
            rederiver_from_args(args),
        )
    else:
        if not args.target_repo:
            parser.error("finish needs --target-repo (it names the repo in README.md)")
        finish(args.work_dir, args.target_repo, args.local_dir, args.token)


if __name__ == "__main__":
    main()
