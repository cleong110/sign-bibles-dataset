# Bible-reference overrides

References for videos whose DBL `metadata.xml` gives none. There is one CSV per project, named for the project as the WebDataset keys slug it. Each row has `video` (the lowercased file stem), `bible-ref` and `evidence`. `prepare_webdataset` uses a row only where `metadata.xml` has no reference for that video, and `build_transcripts` then turns the reference into `biblenlp-vref` and English text as usual.

```
python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.bible_ref_overrides check
```

`check` makes sure that every reference resolves to verses.

## South Sudanese Sign Language

`chronological_bible_translation_in_south_sudanese_sign_language.csv` covers 481 of the 485 videos that were published with no reference or transcripts: the whole `fgh-` series (347 videos) and `sgh-` series (137). The two general introductions (`fgh-00`, `sgh-00`) have no reference in any language, so they stay without one. One `kgh-` video without a reference isn't covered.

Each reference is the one DBL gives the same story and part in the other languages:

- `fgh-NN` follows the CBS story numbering, so its reference is the most common reference of `cbs-NN`, same part, across the ten or eleven other CBS projects. Agreement is unanimous except for four parts where a single language carries the previous story's reference.
- `sgh-NN` follows the numbering of the Kenyan `sgh-` series, the only other project with it, so its reference is the Kenyan one.

Every story's on-screen title card was read by OCR (usually from the topic part) and compared. All 110 cards that show a reference name the same story and book as the reference here. 92 match it exactly. Most of the rest differ by a verse or so at the edges, and two cards have what look like typos (`fgh-35` *Isaiah 52:2-12* for 53:2-12; `sgh-03` *Acts 3:1-31* for 3:1-26, 4:1-31), which the labelled South Sudanese videos and the other CBS languages do too: the cards and DBL's metadata don't always agree. Examples: `fgh-66` card *Luke 22:7-13, Matthew 26:20-35* vs DBL *LUK 22:7-14; MAT 26:21-36*, and `fgh-09` card *Genesis 15:1-20* vs *GEN 15:1-21*. This file follows DBL, like the rest of the dataset. The `evidence` column gives the source and the card's text for each row. The one exception is `fgh-05` (Noah): its card and the labelled `kgh-05` read *Genesis 6:1-22, 7:1-24, 8:1-22, 9:1-17*, but CBS DBL metadata gives *GEN 7:1-24, 8:1-22, 9:1-16*. Its five parts follow the card, and their `evidence` says so. **To do:** ask the creators and/or re-check DBL for this story, and check the video itself for clues to where it starts (the images shown, other on-screen notes). A check of the whole story video (`fgh-05-sssl-3-story`, one frame every 6 s, against the BSB text) shows that it signs Genesis 6 in full: the first ~5 min 20 s, about 30% of the video, covers 6:1-22 in order (wickedness and the LORD's grief, 120 years, Noah and his three sons, building the ark, the flood announced, the animals and food). It then goes through 7:1-24, 8:1-22 and 9:1-17, ending on the rainbow and an end card that repeats the title card's reference. So the card's reference is right for this video. Whether DBL's *GEN 7:1-24, 8:1-22, 9:1-16* is a metadata error or reflects a different edition in other languages is still worth asking.
