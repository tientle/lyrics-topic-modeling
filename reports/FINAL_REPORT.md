# Lyrical Themes Across Genres: Data Preparation and LDA

**Person 1: Kanan Gurbanov**  
**Scope:** Shared data preparation, EDA, LDA, evaluation, topic interpretation, and genre analysis.

This report describes the supplied completed run. If configuration or inputs change, rerun the pipeline and review these interpretations against the new topic IDs. The run metadata and dataset checksum identify the supplied sample. `findings.md` is regenerated automatically; this interpretive report is not overwritten by training.

## Research question and dataset

How do lyrical topic mixtures differ across pop, rock, country, R&B, and hip-hop in a balanced English-language sample?

We used the Genius-cleaned subset of the [Lyrics-MIDI Dataset](https://huggingface.co/datasets/asigalov61/Lyrics-MIDI-Dataset), reading the original lyric-match JSONL rather than MIDI files or generated summaries. Each lyric match provides lyrics, title, artist, source genre tag, and year. Source tags `rap` and `rb` were mapped to hip-hop and R&B. The exact source revision and checksum are in dataset_source.json.

## Data preparation and EDA

The archive contains **28,036 lyric matches**: 13,100 rock, 12,225 pop, 1,502 country, 885 R&B, and 324 hip-hop. These are matches, not unique songs. No required metadata values were missing in this run. Year was audited but was not required for retention or used by LDA.

After removing short lyrics, 27,844 records remained. Artist/title deduplication removed no further records at that stage. Global normalized-lyric deduplication removed 261 records, leaving 27,583. English filtering left 27,277 records, and a minimum of ten LDA tokens left **27,275 eligible songs**.

| Genre | Eligible songs | Sampled songs |
| --- | ---: | ---: |
| Pop | 11,837 | 319 |
| Rock | 12,776 | 319 |
| Country | 1,489 | 319 |
| R&B | 854 | 319 |
| Hip-hop | 319 | 319 |

The smallest genre determines the equal sample size, so the shared dataset has **1,595 songs**, with **867 normalized artist strings**. All eligible hip-hop songs are included; the other genres are sampled with seed 42. This avoids numerical dominance by pop/rock, but it changes the natural genre prevalence and restricts the strength of any genre-level generalization.

Cleaning removes Unicode/HTML artifacts, URLs, Embed artifacts, and section labels while preserving readable lyrics. LDA uses a separate processed field with lowercase alphabetic tokens, English stopwords and generic lyric noise removed. No stemming or lemmatization is used. Repeated choruses remain. `cleaning_audit.csv`, genre counts, lyric-length plots, word frequencies, and artist representation make these choices inspectable.

## LDA model and evaluation

LDA models each song as a mixture of latent topics and each topic as a distribution over words. Genre, artist, title, and year are not features. We used a sparse **count** matrix, batch variational Bayesian fitting, 30 iterations, and topic counts 4, 6, 8, and 10, each with seeds 42 and 77. Vocabulary filters require at least three songs per word and at most 90% document frequency, with a cap of 6,000 words.

An artist-group split produces **1,256 training songs** and **339 validation songs**, with no shared exact normalized artist string. Vocabulary learning during selection uses training lyrics only. All training and validation songs have nonempty vocabulary representations in this run. The split reduces exact artist leakage but does not resolve every alias, collaboration, or near-duplicate.

| Topics | Mean validation document NPMI ↑ | Mean validation perplexity ↓ | Mean topic diversity ↑ | Matched seed cosine ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.1149 | 1,933.0 | 0.7875 | 0.8101 |
| 6 | 0.0768 | 2,223.2 | 0.7667 | 0.6740 |
| 8 | 0.0468 | 2,504.7 | 0.7625 | 0.5720 |
| 10 | 0.0088 | 2,776.8 | 0.7550 | 0.5994 |

**Four topics performed best among the tested settings.** Selection uses the highest mean validation document-level NPMI across seeds; diversity and smaller K break ties. Perplexity, diversity, and seed stability also favor K=4 here. The higher-NPMI seed for that K was 77. This does not establish that four is universally optimal, and two seeds give only a limited stability assessment.

NPMI measures whether a topic's ten leading words co-occur in the same validation documents. This is whole-document NPMI, not c_v or sliding-window NPMI. Perplexity is scikit-learn's approximate held-out likelihood measure and should not be interpreted as classification accuracy. Topic diversity measures word overlap across topics. Seed stability matches topics across runs using full topic-word vector cosine similarity.

For descriptive genre analysis, the selected K/seed was refitted on all 1,595 sampled songs, producing **5,128 vocabulary terms** and no empty-document assignments. The validation numbers above describe candidate fits; they are not independent test scores for the final refit.

## Topic interpretation

The following labels are interpretive summaries based on top words and inspection of representative songs. They are not verified theme annotations. Labels describe broad patterns; songs can mix several topics, and a single topic may combine thematic and stylistic language.

| Final topic | Interpretive label | Evidence and caveat |
| --- | --- | --- |
| 0 | Assertive language and party/performance | Leading terms include slang, profanity, rock, wild, party; representatives include Wild Wild West by Will Smith and Bodyrock by Moby. Much of the separation reflects lexical register and performance language, not one unified subject. |
| 1 | Attraction, desire, and direct address | baby, love, want, girl, make, right; representatives include Whistle by Flo Rida, Dangerous Woman by Ariana Grande, and Art of Seduction by Maxi Priest. Includes dance-oriented and relationship language. |
| 2 | Love and relationship feelings | love, time, heart, away, world, day; representatives include Thats the Way Love Goes by Janet Jackson, Got to Have Your Love by Mantronix, and Shoulda Let You Go by Keyshia Cole. This broad topic overlaps with Topic 1; it is not a cleanly separate theme in every song. |
| 3 | Life, mortality, and dark/spiritual imagery | life, god, soul, rain, night, light, sky; representatives include Headless Cross by Black Sabbath and Of Mist and Midnight Skies by Cradle of Filth. It combines existential language with dark and fantasy narratives, rather than representing religious belief alone. |

Generic contraction tokens such as dont, aint, and cause remain in leading words, showing a limitation of simple preprocessing. Removing more such words might alter topic quality; this run keeps a documented fixed baseline instead of changing preprocessing to force expected themes. Source genre tags also warrant caution: for example, the source labels the Cradle of Filth representative as pop. No genre labels have been manually corrected or independently validated.

## Topic mixtures by genre

The table gives **mean topic probability** across songs in each genre, using all four probabilities per song. A 0.456 entry means an average 45.6% model weight, not that 45.6% of songs are exclusively about that topic.

| Genre | Topic 0: assertive/party | Topic 1: attraction | Topic 2: love/relationships | Topic 3: life/dark imagery |
| --- | ---: | ---: | ---: | ---: |
| Country | 0.049 | 0.268 | 0.486 | 0.198 |
| Hip-hop | 0.456 | 0.222 | 0.207 | 0.115 |
| Pop | 0.059 | 0.198 | 0.528 | 0.215 |
| R&B | 0.088 | 0.347 | 0.484 | 0.082 |
| Rock | 0.058 | 0.160 | 0.432 | 0.350 |

In this sample, hip-hop has the largest mean weight for Topic 0, R&B has the largest for Topic 1, pop has the largest for Topic 2, and rock has the largest for Topic 3. Topic 2 is the largest mean component in country, pop, R&B, and rock, suggesting substantial shared relationship vocabulary across genres. This supports lyrical overlap while also revealing genre-associated differences in language and topic mixtures.

These are descriptive associations, not causal explanations or significance tests. The pipeline also exports dominant-topic shares, but the full mixtures are preferred because reducing each song to its largest topic discards information.

## Deliverables and practical limitations

The implementation supplies the shared cleaned dataset, EDA figures, a count matrix and vocabulary, all LDA experiment scores, topic words and labels, representative songs, song-level topic distributions, genre summaries, and provenance. Teammates should use the shared song_id key and lyrics_clean field. LDA-specific lda_text should not replace readable text in BERTopic or embedding models.

Limitations include MIDI-match selection bias, coarse/noisy source genre tags, equal-size sampling, imperfect language detection, unresolved aliases and near-duplicates, repeated choruses, artist dependence, and loss of context and negation in a bag-of-words model. Coherence and stability metrics supplement interpretation but cannot establish semantic correctness. The final analysis does not implement BERTopic, embeddings, cross-genre similarity, or genre classification; those are outside Person 1's scope.
