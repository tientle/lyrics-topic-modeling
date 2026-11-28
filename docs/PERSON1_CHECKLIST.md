# Person 1 completion checklist

Owner: Kanan Gurbanov

## Data preparation and EDA

- [x] Load the real Lyrics-MIDI Genius-cleaned subset, verify exact archive checksum, and document source variables.
- [x] Select lyrics, artist, title, source genre, year, and provenance.
- [x] Audit missing values and remove required missing/blank values.
- [x] Remove artist/title and normalized-lyric duplicates.
- [x] Filter selected genres and English-language lyrics.
- [x] Inspect initial imbalance and eligible counts; export a reproducible balanced sample.
- [x] Explore song counts, artist counts, lyric lengths, and word frequencies.
- [x] Export a shared cleaned dataset with stable song IDs and a frozen sampling/split manifest.

## LDA

- [x] Implement and document tokenization and stopword/noise removal, preserving readable lyrics separately.
- [x] Generate a sparse document-term count matrix and vocabulary.
- [x] Train batch variational LDA.
- [x] Compare four topic counts and two seeds (eight candidate fits).
- [x] Evaluate document NPMI, perplexity, topic diversity, and matched seed stability on a documented protocol.
- [x] Identify and interpret topics from top words and representative songs; record caveats.
- [x] Export five representative songs per topic.
- [x] Analyze mean topic mixtures and dominant-topic shares by genre.
- [x] Export full song-level topic distributions and dominant-topic assignments.
- [x] Document architecture, choices, actual findings, and limitations.

## Deliverables

- [x] Cleaned dataset: data/processed/songs_clean.csv
- [x] EDA visualizations: reports/figures/01–03
- [x] LDA implementation: src/person1_pipeline.py
- [x] Song-level topic distributions: data/processed/lda_song_topics.csv
- [x] Findings: reports/FINAL_REPORT.md and reports/findings.md
- [x] Guided results notebook, run instructions, exact environment record, and handoff documentation.

Repository invitations and final team agreement on sampling are shared organizational tasks; no invitations or pushes have been performed. The implemented sampling decisions are explicit and reproducible for team review. Other members' BERTopic and similarity implementations are not included.
