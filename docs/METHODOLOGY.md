# Methodology — Person 1

## Dataset and variables

Use the Genius-cleaned subset of `asigalov61/Lyrics-MIDI-Dataset`, pinned to the revision and SHA-256 in `dataset_source.json`. Source URL: https://huggingface.co/datasets/asigalov61/Lyrics-MIDI-Dataset . The downloaded ZIP is approximately 169 MB. Its member `Lyrics/genius_lyrics_cleaned_matches.jsonl` has one JSON list per line: `[match_key, midi_filenames, lyric_matches]`. Each lyric match is an object with `artist`, `title`, `tag`, `year`, and `lyrics`. We flatten **lyric matches**, not MIDI files, into initial records; one MIDI match can have multiple lyric records. We use original lyrics, never synthetic summaries, as model input. MIDI processing is unnecessary for the stated NLP question.

The source card lists 28,036 lyric matches for this subset. The pipeline checks actual fields and counts. Five source tags are mapped: `pop→pop`, `rock→rock`, `country→country`, `rb→r&b`, `rap→hip-hop`. These are source annotations, not manually verified or independently predicted genre ground truth. Artist strings can contain collaborations and are not resolved to canonical individual artists.

## Cleaning, English filtering, and sampling

1. Audit missingness in all five relevant source variables. Drop missing/blank artist, title, lyrics, or genre; retain missing year because year is not a model input.
2. Retain the five selected genres. Normalize Unicode/HTML, remove square-bracket section markers, URLs, standalone section labels, and Embed artifacts. Preserve readable line breaks and lyric wording in lyrics_clean. Preserve original lyrics separately.
3. Require at least 50 word-like tokens before LDA processing. Exact deduplication first uses normalized artist/title, preferring the longest version, and then normalized lyric hashes globally, removing exact covers/repeats even when metadata differ. The retained record supplies the genre if duplicates disagree. Removed record metadata are exported. Near-duplicate versions may remain.
4. Detect language with langdetect 1.0.9, deterministic detector seed 42, and the first 10,000 characters of each cleaned lyric. Keep English probability ≥0.90. Detector probabilities are model confidence scores, not calibrated guarantees. Slang and short/mixed-language content may be disproportionately filtered.
5. Require at least ten retained LDA tokens. Count all eligible songs by genre. Sample the same number from each genre: the smaller of 500 and the smallest eligible genre count. Sample without replacement, stable-sort by ID first, seed 42. The sample therefore reflects balanced genre comparisons rather than natural genre prevalence.
6. Derive stable song IDs from normalized artist, title, and cleaned lyric hash using 24 hexadecimal SHA-256 characters. Freeze selected IDs and an artist-group split in sample_manifest.csv. A song ID identifies a lyric version; changing substantive lyric content can change its ID. GroupShuffleSplit holds out approximately 20% of normalized artist strings, not necessarily exactly 20% of songs or each genre. No exact normalized artist string appears in both partitions. Featured-artist naming variants can still overlap in real performers.

## LDA-specific processing and architecture

Lowercase text, remove internal apostrophes, tokenize alphabetic English sequences of at least three letters, and remove scikit-learn English stopwords plus explicitly listed vocalizations, section markers, contraction fragments, and common generic lyric words. Inspect EXTRA_STOP in the implementation for the exact list. This baseline does not stem or lemmatize. This keeps words interpretable and avoids separate model downloads; inflected variants can split topic weight. Negations and some thematic nuance are lost. Choruses remain repeated, so their frequency contributes to counts.

CountVectorizer creates a **sparse document-term count matrix**, not TF-IDF. Keep terms in at least three training songs and at most 90% of training songs, with a maximum vocabulary of 6,000. Fit the vocabulary only on training songs during model selection. Audit empty-vocabulary rows; they are excluded from evaluation rather than receiving misleading inferred results. The final descriptive fit builds its vocabulary on all sampled songs and flags empty rows in exports.

scikit-learn LatentDirichletAllocation uses variational Bayesian inference with batch updates, 30 iterations, single-process fitting, and topic counts K=4,6,8,10. Fit each K with random seeds 42 and 77. Default symmetric document-topic and topic-word priors are 1/K. Each song is modeled as a mixture of topics; each topic is a probability distribution over vocabulary words. The model does not receive genre, artist, title, or year as features.

## Evaluation and model selection

- **Document-level normalized pointwise mutual information (NPMI):** For each topic's ten highest-weight words, compute pairwise NPMI from binary word presence in validation songs and average over pairs/topics. For pair (i,j), score is `log(P(i,j)/(P(i)P(j))) / -log(P(i,j))`. Unseen pairs receive -1, including validation-absent terms; pairs appearing in every validation document receive 0. This explicit implementation is whole-document NPMI, **not sliding-window NPMI and not c_v coherence**. Higher values favor co-occurring top words but do not guarantee semantic quality.
- **Validation perplexity:** scikit-learn's approximate perplexity on nonempty held-out documents. Lower is better probabilistic fit, but it may disagree with interpretability. It is comparable here because candidates share a vocabulary/split. This is exploratory validation, not an untouched test set.
- **Topic diversity:** unique words across the K×10 topic-word slots divided by K×10. Higher means less repetition across topics.
- **Seed stability:** cosine similarity of full topic-word vectors, matched one-to-one across the two runs using the Hungarian assignment. Average matched cosine is reported. Two seeds do not establish full robustness.

Select K by highest mean validation NPMI across seeds. Break ties by higher mean diversity and then smaller K. Choose that K's seed with the higher validation NPMI, smaller seed on ties. Scores support a transparent exploratory default; review topic words and representative songs for interpretability and document any later override. Preserve the chosen validation model in `models/lda_validation.joblib`.

Refit the selected K/seed on **all sampled songs** with a new full-sample vocabulary, saving `models/lda_final.joblib`. Validation scores belong to the candidate models, not to this final refit. Final topic IDs are defined by the final model and cannot be assumed to align to a different model/refit. Use the final fit only for descriptive full-sample exports.

## Topic interpretation and genre analysis

Export top words and the five songs with the largest probability for every topic, even if the topic is not their dominant topic. Keyword labels in topics.csv are automatic placeholders; human theme labels and explanations are recorded separately after inspecting the actual run. Topic labels are interpretations, not ground truth.

Every modeled song has a full vector of topic probabilities summing to one, a dominant topic, and its probability. For each genre, average the **full probability vectors** and separately compute dominant-topic shares. Heatmaps display mean probabilities, avoiding the information loss of treating each song as having only one topic. These are descriptive sample associations. We do not claim significance, causation, or generalization to all songs. Artist-level correlation, source selection, genre tagging, deduplication choices, and sampling affect results.

## Reproducibility and handoff

Save source revision/checksum, configuration, exact package lock, data checksum, row manifest, metrics, audit files, final model, count matrix, and matrix row order. Teammates use the identical songs and IDs. For an LDA/BERTopic comparison, agree on the same split and coherence definition/tokenization; direct c_v-versus-NPMI comparisons are invalid. BERTopic noise assignments and coverage must be reported by its owner. No BERTopic or similarity implementation is included here.
