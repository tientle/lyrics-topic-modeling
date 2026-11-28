# Shared data dictionary

`songs_clean.csv` is UTF-8 CSV with quoted multiline lyrics. Read it with `pandas.read_csv`; do not split it into lines manually. One row represents one sampled, deduplicated lyric version.

| Field | Meaning |
| --- | --- |
| song_id | Stable `song_` plus 24 hex characters from normalized artist/title/lyric hash; join key |
| title, artist | Source metadata, readable strings |
| source_genre | Original source tag (pop, rock, country, rb, rap) |
| genre | Mapped genre (pop, rock, country, r&b, hip-hop) |
| year | Source year, may be missing; not independently verified |
| lyrics | Original source lyric text |
| lyrics_clean | Readable lyric text after artifact/section-marker cleanup; for teammates' models |
| lda_text | Space-separated lowercase retained tokens; only for LDA |
| word_count | Count of word-like tokens in lyrics_clean before LDA filtering |
| english_probability | langdetect confidence for English, using up to 10,000 characters |
| language | en for retained rows |
| lyric_hash | SHA-256 of casefolded, word-normalized lyrics_clean; exact-dedup key |
| artist_key, title_key | Unicode-normalized casefolded word strings for grouping/deduplication |
| source_row | One-based line number in the source JSONL; multiple matches can share a line |
| midi_files | JSON array encoded as a CSV string; provenance only, MIDI files not extracted |
| split | train or validation, disjoint by exact artist_key |
| dataset_id | Hugging Face source identifier |

`sample_manifest.csv` freezes song_id, genre, artist_key, and split. Use it unchanged.

`lda_song_topics.csv` includes song_id, artist, title, genre, split, `topic_00`...`topic_K-1`, model_status, dominant_topic, and dominant_probability. Topic columns are the final model's probability mixture and sum to 1 for modeled rows. If a document has no terms in the final vocabulary, model_status is empty_vocabulary and its probabilities/topic are missing. Never treat missing mixtures as zero-probability topics. The final model uses the full sample; `split` remains available for teammates but does not mean that these final assignments are held-out predictions.

`reports/topics.csv` has topic_id, automatic suggested_label, top_words, descriptive corpus_document_npmi, and blank human interpretation fields. `reports/topic_interpretations.csv` stores the completed human-readable review of the supplied run. Keep topic IDs aligned with the final fitted model.

The numeric matrix `models/document_term_matrix.npz` is sparse, with rows ordered by `models/matrix_song_order.csv`, and columns by `models/vocabulary.csv`. Rebuildable model files stay out of Git.
