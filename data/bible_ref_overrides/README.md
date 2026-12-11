# Bible-reference overrides

References that fill in or correct DBL's `metadata.xml`. There is one CSV per project, named for the project as the WebDataset keys slug it. Each row has `video` (the lowercased file stem), `bible-ref` and `evidence`. `prepare_webdataset` uses a row in place of the `metadata.xml` reference for that video, and `build_transcripts` then turns it into `biblenlp-vref` and English text as usual. Where DBL gave a different reference, the sample keeps DBL's in `dbl-bible-ref`, so corrections can be traced and undone.

Most rows fill in videos that DBL left without a reference (South Sudanese, below). A correction needs evidence from the video itself, such as its title card or what it signs, written in `evidence`.

## What a reference means

DOOR's chronological series are story-based, so a reference names a story, not a list of signed verses. Chronological Bible Translation (CBT) translates every verse in the range, though the order may change. Chronological Bible Stories (CBS) keep the story's content but may leave verses out or add one from another chapter, and their title cards say "(Selected Verses)" (Van der Walt et al. 2021, *Stellenbosch Papers in Linguistics Plus* 61, footnote 6). DBL gives one reference per story, so every part (topic, intro, passage, more info, dialogue) carries it, but only the passage signs the Scripture text. CBS references are one shared template: for all 110 stories, the 11 CBS languages have the identical reference, so an error in one is an error in all.

```
python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.bible_ref_overrides check
```

`check` makes sure that every reference resolves to verses.

## South Sudanese Sign Language

`chronological_bible_translation_in_south_sudanese_sign_language.csv` covers 481 of the 485 videos that were published with no reference or transcripts: the whole `fgh-` series (347 videos) and `sgh-` series (137). The two general introductions (`fgh-00`, `sgh-00`) have no reference in any language, so they stay without one. One `kgh-` video without a reference isn't covered.

Each reference is the one DBL gives the same story and part in the other languages:

- `fgh-NN` follows the CBS story numbering, so its reference is the most common reference of `cbs-NN`, same part, across the ten or eleven other CBS projects. Agreement is unanimous except for four parts where a single language carries the previous story's reference.
- `sgh-NN` follows the numbering of the Kenyan `sgh-` series, the only other project with it, so its reference is the Kenyan one.

Every story's on-screen title card was read by OCR (usually from the topic part) and compared. All 110 cards that show a reference name the same story and book as the reference here. 92 match it exactly. Most of the rest differ by a verse or so at the edges, and two cards have what look like typos (`fgh-35` *Isaiah 52:2-12* for 53:2-12; `sgh-03` *Acts 3:1-31* for 3:1-26, 4:1-31), which the labelled South Sudanese videos and the other CBS languages do too: the cards and DBL's metadata don't always agree. Examples: `fgh-66` card *Luke 22:7-13, Matthew 26:20-35* vs DBL *LUK 22:7-14; MAT 26:21-36*, and `fgh-09` card *Genesis 15:1-20* vs *GEN 15:1-21*. This file follows DBL, like the rest of the dataset. The `evidence` column gives the source and the card's text for each row. The one exception is `fgh-05` (Noah), which follows its card: *Genesis 6:1-22, 7:1-24, 8:1-22, 9:1-17*. A check of the whole story video (`fgh-05-sssl-3-story`, one frame every 6 s, against the BSB text) shows that it signs Genesis 6 in full: the first ~5 min 20 s, about 30% of the video, covers 6:1-22 in order. It then goes through 7:1-24, 8:1-22 and 9:1-17 and ends on an end card that repeats the title card's reference.

## CBS story 5 (Noah), all CBS languages

DBL gives every CBS language *GEN 7:1-24, 8:1-22, 9:1-16* for story 5. The passage videos in Kenyan, Ghanaian, Nigerian and Tanzanian Sign Language were checked (one frame every 8 s over the first 7 min), and all four sign Genesis 6 first: the LORD's grief over the earth, the 120 years, Noah and his three sons, the instructions for the ark, the animals and the food. That takes about 22-29% of each video. The Nigerian passage opens on a card reading *Genesis 6:1-22, 7:1-24, 8:1-22, 9:1-17 (Selected Verses)*, as the South Sudanese card does. So the five parts of `cbs-005` in all 11 CBS projects (55 videos) use *GEN 6:1-22, 7:1-24, 8:1-22, 9:1-17*, and DBL's reference is kept in `dbl-bible-ref`.

## CBS story 7 (The Lord calls Abram), all CBS languages

DBL gives every CBS language *GEN 12:1-12, 13:1-18* for story 7. Every legible title card (bqn, eth, gse, ker, lsb, nsi, rsl, tza, ugn, and South Sudanese `fgh-07`) reads *Genesis 12:1-20, 13:1-18*. The Ghanaian and Kenyan passage videos were checked (one frame every 10 s): CBS passages share one set of labelled background illustrations, and both show Egypt and Sarai (12:10-13), Pharaoh's palace (12:14-16), the LORD striking Pharaoh's house (12:17), Pharaoh confronting Abram (12:18-19) and Abram sent away (12:20) before chapter 13 (Bethel, Lot, the Jordan valley, Hebron). So 12:1-12 is a typo for 12:1-20: the five parts of `cbs-007` in all 11 CBS projects (55 videos) and South Sudanese `fgh-07` use *GEN 12:1-20, 13:1-18*, with DBL's reference kept in `dbl-bible-ref`.

## Other CBS stories

A card-vs-DBL comparison of all 110 stories in all 11 languages found most other differences to be one verse at an edge. Video checks of story 30 (1 Samuel 1-3) and story 20 (Exodus 12) fit DBL, so those keep it.
