# Search OSB by sign

A benchmark for finding where a sign is used in OSB videos: "where else did we use this sign?" It's the proof of concept for task T3 of the Hands of Hope grant. It starts with ASL, the only OSB language with sign-level labels.

The benchmark is separate from any search system. A system reads `queries.csv` and writes a run, and `evaluate.py` scores the run.

## Ground truth

The ground truth is the Avodah gloss annotations (`osb_glosses/osb_glosses_v1_4.parquet` on the Hub, CC BY-SA 4.0 by Avodah, Inc.). They label 681 signs in 10 ASL Chronological Bible Translation passages, mapped to ASL Citizen glosses. Rows with no ASL Citizen gloss are dropped, which leaves **558 occurrences of 92 glosses**. 63 glosses occur at least twice, but only 12 occur in more than one video. GOD, ISRAEL, ARMY and KING account for a third of all occurrences.

One annotated video, CBT-039 *David Faces Goliath* (173 annotations), is not on the Hub because its mp4 is over 2 GB. Its pose file is in the full build on Box.

## Tasks

| Task | Query | Relevant |
| --- | --- | --- |
| `example` | one annotated occurrence (video, start, end): the system cuts the clip itself | every other occurrence of the same gloss |
| `gloss` | the ASL Citizen gloss as text | every occurrence of the gloss |

Relevance grades: **3** for the same gloss, **2 / 1** for a gloss judged to look like it (`similar` / `borderline` in a lookalike review CSV passed with `--lookalikes`). NDCG@10 uses the grades. MRR, MAP, P@10 and R@10/100 count only grade 3. In these 10 videos, lookalike credit barely applies: of the 310 reviewed Similar But Not the Same pairs, only WATER–WINE has both glosses annotated.

## Matching hits to occurrences

A run lists spans, not ids, so `evaluate.py` matches each hit to an occurrence in the same video whose midpoint is within ±1 s of the hit's midpoint. This is the same tolerance as the OSB sign-spotting evaluation. Each occurrence is credited once. Hits on the query's own occurrence are dropped. Results are averaged over queries and also over glosses, so the few very frequent glosses don't dominate.

`--cross-video` keeps only relevant occurrences in other videos (a different story, and usually a different signer). This is the hard case and the one that matters for a translation team.

## Usage

```bash
python -m sign_bibles_dataset.tasks.sign2video.sign_search.build_queries bench/ \
    [--lookalikes visual_review.csv]
# ... run a system, e.g. signclip-inference examples/osb_sign_search.py, to get run.csv
python -m sign_bibles_dataset.tasks.sign2video.sign_search.evaluate bench/ run.csv [--cross-video]
python -m sign_bibles_dataset.tasks.sign2video.sign_search.evaluate bench/ --random-baseline videos.csv
```

Run columns: `query_id, rank, video_id, start_sec, end_sec` (rank 0 = best; extra columns are ignored).

## First results (2026-12-18)

SignCLIP `asl_finetune` was run on MediaPipe poses with 0.65 s windows, a 0.1 s stride and one hit per 0.65 s, using the top 100 hits. Scores are averaged over queries.

| System | Task | Queries | NDCG@10 | MRR | R@100 |
| --- | --- | --- | --- | --- | --- |
| Random | example | 529 | 0.006 | 0.028 | 0.035 |
| Same video, nearest in time | example | 529 | 0.050 | 0.133 | 0.181 |
| SignCLIP | example | 529 | 0.368 | 0.642 | 0.323 |
| Random | example, cross-video | 257 | 0.007 | 0.027 | 0.034 |
| SignCLIP | example, cross-video | 257 | 0.030 | 0.077 | 0.056 |
| Random | gloss | 92 | 0.000 | 0.005 | 0.022 |
| SignCLIP (text prompt) | gloss | 92 | 0.081 | 0.116 | 0.187 |

SignCLIP finds other uses of a sign by the same signer in the same video well, and much better than a baseline that just returns nearby moments. Across videos it is barely above random. Gloss-text search finds at least one correct occurrence for 33 of the 92 glosses.
