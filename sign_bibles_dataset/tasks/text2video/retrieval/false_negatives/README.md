# False negatives in the retrieval tasks

Code to measure how often a retrieval task's negatives share content with the query verse (a Gospel
parallel, a quotation, a repeated formula), and what mined hard negatives would change. The findings
are in [REPORT.md](REPORT.md).

## Rerun

Install the package with the `false-negatives` extra (it adds `fastembed`, which runs the embedding
models with ONNX, on CPU, and `matplotlib` for the figures):

```
pip install -e ".[false-negatives]"
```

Then, from any directory:

```
M=sign_bibles_dataset.tasks.text2video.retrieval
python -m $M.hub_metadata metadata.parquet            # sample metadata from the Hub, ~10 min
python -m $M.build_tasks metadata.parquet --output-dir tasks
python -m $M.false_negatives.data fn_data             # OpenBible and N1904 files, pinned commits
ARGS="--metadata metadata.parquet --tasks-dir tasks --data-dir fn_data --out fn_out"
python -m $M.false_negatives.measure $ARGS            # bge-base-en-v1.5, ~3 min on 4 cores
python -m $M.false_negatives.measure $ARGS --model sentence-transformers/all-MiniLM-L6-v2
python -m $M.false_negatives.measure $ARGS --model Qwen/Qwen3-Embedding-0.6B-Q
python -m $M.false_negatives.mined $ARGS
python -m $M.false_negatives.grade --tasks-dir tasks --negatives fn_out/negatives_bge-base-en-v1.5.parquet \
    --output-dir tasks_graded                         # adds the relevance column for NDCG@10
python -m $M.false_negatives.compare_models BAAI/bge-base-en-v1.5 \
    sentence-transformers/all-MiniLM-L6-v2 Qwen/Qwen3-Embedding-0.6B-Q --data-dir fn_data --out fn_out
python -m $M.false_negatives.plots --data-dir fn_data --out fn_out   # REPORT.md's figures
```

| Module | Does | Writes to `--out` |
|---|---|---|
| `data.py` | downloads the OpenBible cross-references and the N1904 Aland synopsis features | |
| `measure.py` | flags every (query, negative) pair; prints the share of queries with a flagged negative | `negatives_<model>.parquet`, `summary_<model>.csv`, `calibration_<model>.json`, `emb_<model>.npz` |
| `mined.py` | the 9 most similar videos per query as mined negatives; parallels across splits | `mined_video_<model>.parquet`, `cross_split_<model>.parquet` |
| `grade.py` | adds graded `relevance` (2 / 1 / 0) to the candidate files | (its own `--output-dir`) |
| `compare_models.py` | how well each model separates known parallels from random pairs; agreement | |
| `plots.py` | REPORT.md's figures | (`figures/` next to it, or `--figures-dir`) |
| `parallels.py` | loads the relation lists as `vref.txt` lines | |

`hand_labels.csv` holds 48 hand-labelled (query, closest negative verse) pairs, 12 from each bge
similarity band, used by `compare_models.py`. Labels: A same content or wording that can't be told
apart, B shared formula about a different event, C related theme, D unrelated. `label` is the
reviewed label, `claude_label` the first-pass label by Claude, `reviewed` whether a person has checked
the pair (all 48 have), and `reviewer_note` the reviewer's comments. [LABELLING.md](LABELLING.md) is the guideline for
the 0 to 3 relevance levels that replace A to D.

OpenBible and N1904 number verses in English versification; they are mapped onto `vref.txt`'s Original
versification with `load_vref_map(versification="English")`.
