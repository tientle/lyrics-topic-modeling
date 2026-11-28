# Person 1: Data Preparation and LDA

Owner: Kanan Gurbanov

## Actual run

The balanced English-language sample contains 1,595 songs from 867 normalized artist names, across five genres (319 per genre).
LDA selected 4 topics from the configured grid. The final vocabulary has 5,128 words.
The selection score uses an artist-disjoint validation partition. The final model is refitted on all sampled songs for descriptive genre analysis; its outputs are not independent test results.

## Genre patterns

- country: highest mean weights are topic_02 (0.486), topic_01 (0.268).
- hip-hop: highest mean weights are topic_00 (0.456), topic_01 (0.222).
- pop: highest mean weights are topic_02 (0.528), topic_03 (0.215).
- r&b: highest mean weights are topic_02 (0.484), topic_01 (0.347).
- rock: highest mean weights are topic_02 (0.432), topic_03 (0.350).

Topic IDs are local to this final model. Consult topics.csv and representative_songs.csv to interpret them; automatic keyword labels are provisional.

## Limits

This is a MIDI-matched subset, not a representative sample of all music. Balancing changes natural genre prevalence. Source tags are coarse single labels; hip-hop maps from rap and R&B from rb. English language detection can reject slang or mixed-language lyrics. Exact lyric and artist/title deduplication does not remove every near-duplicate or cover. Repeated choruses remain and can affect topics. Songs by prolific artists remain correlated. Word-based LDA loses context, word order, irony, and negation. Document NPMI depends on corpus and vocabulary and is not human interpretability. Two seeds give a limited stability check. No causal or statistical significance claim is made.

## Team handoff

Use data/processed/songs_clean.csv for the same songs and song_id keys. BERTopic and similarity work should start from lyrics_clean, not lda_text. LDA probabilities are in data/processed/lda_song_topics.csv. Keep sample_manifest.csv unchanged for model comparison. See docs/DATA_DICTIONARY.md and docs/METHODOLOGY.md.
