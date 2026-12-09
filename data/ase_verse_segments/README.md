# ASL verse-segment annotations

Hand-made verse segments for the 136 American Sign Language (`ase`) videos that have more than one segment: 83 from *Chronological Bible Translation in American Sign Language (119 Introductions and Passages)* and 53 from the *Expanded with More Information* project. There is one folder per project.

Each `<video>.ocr.manualedit.csv` has `frame_index,text` rows. A segment starts at each `frame_index` (0-based) and runs to the frame before the next row, or to the last frame of the video. A row with empty `text` starts a stretch that belongs to no segment. `text` is the verse reference shown in the top-left corner of the video. `prepare_webdataset.build_transcripts` reads the file from beside each video and turns each reference into `bible-ref`, `biblenlp-vref` and English text.

File names are the videos' file stems, lowercased as in the WebDataset keys.

## Where these came from

The first commit holds the files exactly as they were used for the published Hub data: they were rebuilt from the `transcripts.json` of each sample on `bible-nlp/sign-bibles`, and running them back through `build_transcripts` gives the published transcripts unchanged (frames, references, vrefs and text) for all 136 videos. The next commit corrects 12 of them after a frame-by-frame check against the on-screen references (wrong references, missing boundaries, an unlabelled stretch and repeated rows).

## Tools

```
python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.ase_verse_segments check
python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.ase_verse_segments install VIDEO_DIR --dry-run
```

`check` reports rows out of order, a reference repeated in consecutive rows, a comma where the chapter colon should be, and references with no verses. `install` copies each file beside its video (matched on the lowercased file stem) before a rebuild.
