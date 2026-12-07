# Song Lyrics and Topic Modeling

Research question: **How do lyrical themes differ across music genres, and can NLP identify similarities between songs and artists across genres?**

The project combines shared data preparation and LDA, embedding-based BERTopic modeling, and song/artist similarity analysis on a balanced English-language Lyrics-MIDI sample of pop, rock, country, R&B, and hip-hop.

| Contribution | Contributor | Implementation |
| --- | --- | --- |
| Data preparation, EDA, and LDA | Kanan Gurbanov | `src/person1_pipeline.py`, `notebooks/01_person1_results.ipynb` |
| Embeddings and BERTopic | Tien Le | `notebooks/02_bertopic.ipynb` |
| Song/artist similarity and visualization | Sneha Malakar | `notebooks/03_song_similarity.ipynb` |

## Open and run in VS Code

1. Open this entire folder in VS Code: **File → Open Folder**.
2. Install Microsoft's **Python** extension. Install Microsoft's **Jupyter** extension to run the notebooks.
3. Open **Terminal → New Terminal**. On macOS/Linux run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -m venv .venv`, then `.venv\Scripts\Activate.ps1`. If activation is restricted, run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe src/person1_pipeline.py` directly. Select that interpreter using **Python: Select Interpreter** in VS Code. The bundled settings default to the macOS/Linux path.

Select that environment as the notebook kernel. Open `notebooks/03_song_similarity.ipynb` and run all cells from top to bottom to reproduce the similarity analysis using the supplied shared outputs. It does not retrain LDA, BERTopic, or the embedding model.

To rebuild data preparation and LDA instead:

```bash
python src/person1_pipeline.py
```

The first run downloads a checksum-verified archive of approximately 169 MB. It reads only the lyrics JSONL file, not the MIDI files or source Python code. Preparation includes language detection over the complete deduplicated eligible pool and can take several minutes. LDA then fits eight candidate models and one final model. Progress appears in the terminal. No Hugging Face token is required for this public dataset. Running again replaces generated analysis outputs.

To rerun the models without repeating language detection:

```bash
python src/person1_pipeline.py --reuse-cleaned
```

Use the full command after changing `config.json`. The shortcut refuses a changed configuration or source. `requirements-lock.txt` records the exact environment used for the supplied data-preparation/LDA run; the smaller requirements.txt allows compatible installations on different systems. Different package versions can change numerical results slightly.

## Data preparation and LDA: what to open first

- `reports/FINAL_REPORT.md` — interpreted findings and limitations from the supplied run.
- `reports/findings.md` — automatically generated numerical summary.
- `reports/figures/` — six figures for EDA, model selection, topics, and genres.
- `notebooks/01_person1_results.ipynb` — optional guided results walkthrough; it reads supplied outputs and does not rerun training.
- `src/person1_pipeline.py` — commented, rerunnable implementation.
- `docs/EXPLANATION.md` — plain-language explanation and presentation talking points.

## Song similarity and visualization

Open `notebooks/03_song_similarity.ipynb` in VS Code with the project Python environment selected. All dependencies are listed in the shared `requirements.txt`. The notebook works from the repository root or its `notebooks` folder.

The numbered workflow covers validated data joins, original-space cosine similarity, cross-genre case studies, PCA/UMAP maps, neighbor agreement and baselines, artist centroids and supporting song pairs, outlier investigation, a genre-theme heatmap, the interactive map, and findings. It preserves Sneha's lyric interpretations and includes contribution and AI-assistance documentation.

### Saved outputs

| Output | Location |
| --- | --- |
| Combined metadata and PCA/UMAP coordinates | `outputs/similarity_analysis/song_map.csv` |
| Song-neighbor rankings and cross-genre examples | `outputs/similarity_analysis/*neighbors.csv`, `*cross_genre.csv` |
| Genre, artist, and topic neighbor agreement | `outputs/similarity_analysis/grouping_summary.csv` |
| Artist coverage, centroid rankings, and supporting song pairs | `outputs/similarity_analysis/artist_sample_counts.csv`, `artist_pairs.csv`, `jay_z_biggie_song_pairs.csv` |
| Outlier candidates and their neighbors | `outputs/similarity_analysis/outlier_candidates.csv`, `outlier_neighbors.csv` |
| Genre-theme counts and percentages | `outputs/similarity_analysis/genre_theme_counts.csv`, `genre_theme_percentages.csv` |
| Eight saved static figures | `outputs/similarity_analysis/figures/` |
| Input checksums, settings, and exact package versions | `outputs/similarity_analysis/run_metadata.json` |
| Standalone interactive song map | `outputs/InteractiveMap/interactive_song_map.html` |

The interactive HTML opens offline in a browser and supports genre, LDA topic, BERTopic theme, and selected-artist views with hover details. There are 13 CSV exports in total.

Use `song_id` for handoff joins and `embedding_index` to locate vectors; BERTopic assignments are joined through validated `lyric_hash` values. Cosine comparisons use the original 384-dimensional embeddings. The neighborhood analysis excludes BERTopic's Unassigned category as queries but retains those songs as neighbor candidates. Findings are descriptive; significance testing remains deferred. Artist centroids describe sampled songs, not full catalogs. Review interpretations after changing data or settings.

## Data preparation and LDA: deliverables and team handoff

| Deliverable | Location |
| --- | --- |
| Shared balanced cleaned dataset, readable and LDA text | `data/processed/songs_clean.csv` |
| Frozen IDs, genres, artist groups, validation split | `data/processed/sample_manifest.csv` |
| Every song's full LDA topic mixture and dominant topic | `data/processed/lda_song_topics.csv` |
| Cleaning decisions, missingness and removed duplicates | `reports/*audit.csv`, `reports/missing_values.csv`, `reports/duplicate_*.csv` |
| EDA counts, lengths, frequencies, artist representation | `reports/eda_by_genre.csv`, `reports/word_frequencies.csv`, `reports/artist_representation.csv` |
| Eight experiment scores and aggregated selection/stability | `reports/lda_experiments.csv`, `reports/model_comparison.csv` |
| Topic words and representative songs | `reports/topics.csv`, `reports/representative_songs.csv` |
| Genre topic means and dominant-topic shares | `reports/genre_topic_means.csv`, `reports/genre_dominant_topic_shares.csv` |
| Configuration, checksum and package provenance | `config.json`, `dataset_source.json`, `reports/run_metadata.json`, `requirements-lock.txt` |
| Local saved models, count matrix, vocabulary and row order | `models/` (regenerated; excluded from Git) |

Teammates should join results using `song_id`. Start BERTopic/embeddings from **lyrics_clean**; **lda_text** is specifically processed for LDA. Do not resample independently. Topic numbers are arbitrary within a model and do not directly align with BERTopic topic numbers. The final full-sample LDA outputs describe this sample; the saved validation model is separate. See `docs/DATA_DICTIONARY.md` and `docs/METHODOLOGY.md`.

## Contributing changes

Work on a feature branch, inspect `git status` and the staged changes, then commit and push that branch and open a pull request targeting `main`. Repository write access or a fork is required. Never place authentication tokens in source files or remote URLs, and do not force-push shared history.

The source archive, project environment, and rebuildable model binaries are excluded by `.gitignore`. Analysis CSVs, figures, notebooks, and the standalone map can be shared through the repository. Dataset-derived content retains its source attribution and licensing; see `DATA_LICENSE.md`.

## Validation

```bash
python -m unittest discover -s tests -v
```

The tests check cleaning behavior, the NPMI calculation, and integrity of the generated handoff files (unique IDs, exact deduplication, artist-disjoint splits, complete joins, normalized topic probabilities, and genre means).
