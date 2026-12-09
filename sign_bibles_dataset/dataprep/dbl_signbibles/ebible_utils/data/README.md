# Bundled data

## vref.txt

An **unedited** copy of `metadata/vref.txt` from the [eBible corpus](https://github.com/BibleNLP/ebible). The file is the same at commits `05fa7c8` (2023) and `c531ff2` (2025). It lists one verse per line in the **Original** versification, which uses Hebrew numbering in the Old Testament. A *vref index* is a line number in this file, starting from 0.

`tests/test_versification.py` checks its sha256, so it can't drift from upstream. Don't edit it. A citation that uses different verse numbers goes through `versification.py`. An earlier copy had its `DAN 6:1` line renamed to `DAN 5:31` by hand; that edit has been removed.

## eng-engbsb.txt

The Berean Standard Bible (public domain), one line per `vref.txt` line, **converted to Original versification**.

eBible's own `corpus/eng-engbsb.txt` can't be used as it is. eBible's versification detection was broken when the file was extracted (BibleNLP/ebible#43, #69), with two results:
- each English verse sits on the line with its *English* number;
- the 136 verses that exist only in English numbering were dropped. These include Daniel 5:31, Malachi 4, Joel 2:28-32 and Acts 19:41.

This copy was built from two sources:
- eBible's file (sha256 `27feb880…bca9545`, identical at `c531ff2`), with every verse moved to its Original line. For example, English Daniel 5:31 is now on `DAN 6:1` and English Malachi 4:1 on `MAL 3:19`.
- The 136 dropped verses, taken from the BSB USFM in [BrianMacIntosh/bsb-wikidata](https://github.com/BrianMacIntosh/bsb-wikidata), `bsb_usfm_original/` at `d101439`. The project says that text is unchanged from the BSB.

The command:

```
python -m sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.reversify_ebible_text \
    ebible/corpus/eng-engbsb.txt ebible/metadata/vref.txt \
    sign_bibles_dataset/dataprep/dbl_signbibles/ebible_utils/data/eng-engbsb.txt \
    --fill-usfm bsb-wikidata/bsb_usfm_original
```

Known gaps:
- Verses the BSB omits, such as Matt 17:21 and Acts 8:37, are blank, as before.
- The titles of the Psalms are not verses in English numbering, so their Original lines are blank. For example, `PSA 51:1-2` is blank and English Psalm 51:1 is on `PSA 51:3`.
- English 2 Cor 13:14 ("The grace of the Lord Jesus Christ…") has no Original line in the Paratext versification files that `sil-machine` uses, so it is left out.

Once eBible re-extracts its corpus with working versification detection, this file can be replaced by eBible's own.

## usfm_book_identifiers.csv

Made from https://ubsicap.github.io/usfm/identification/books.html.
