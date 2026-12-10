# Evidence for OSB data-quality issues (December 2026)

Images and tables referenced from issues on BibleNLP/sign-bibles-dataset. Everything here was read from the published Hub dataset `bible-nlp/sign-bibles` with HTTP range requests; nothing in the dataset was changed. This branch holds evidence only, no code.

- `xki-copies/`: Kenyan kgh-/sgh- videos that are copies of cbs- videos (`xki_copy_groups.csv`: every group with its splits), and kgh-005 vs cbs-005.
- `same-video/`: frames at the same times from videos stored under two or three different story keys (ugn, nsi, tza).
- `dialogue-pose/`: contact sheets of dialogue videos with both pose tracks marked (green box = DWPose shoulder centre, cyan = MediaPipe; red/orange bars along the bottom = motion in the left/right half of the frame), per-video results, and frames from a video whose pose stops early.
- `title-cards/`: source title cards that show the wrong reference.
- `card-placement/`: reference cards inside passage videos (eth section card, anp and tza cards ~20 s in, nsi running verse label).
