# Song Lyrics and Topic Modeling — Person 1

**Owner: Kanan Gurbanov.** This folder contains only data preparation, exploratory data analysis (EDA), and Latent Dirichlet Allocation (LDA). BERTopic, song similarity, embeddings, and their visualizations belong to the other team members.

Research question: **How do lyrical topic mixtures differ across pop, rock, country, R&B, and hip-hop in a balanced English-language Lyrics-MIDI sample?**

## Open and run in VS Code

1. Open this entire folder in VS Code: **File → Open Folder**.
2. Install Microsoft's **Python** extension. The **Jupyter** extension is optional for the results notebook.
3. Open **Terminal → New Terminal**. On macOS/Linux run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/person1_pipeline.py
```

On Windows PowerShell, use `py -m venv .venv`, then `.venv\Scripts\Activate.ps1`. If activation is restricted, run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe src/person1_pipeline.py` directly. Select that interpreter using **Python: Select Interpreter** in VS Code. The bundled settings default to the macOS/Linux path.

The first run downloads a checksum-verified archive of approximately 169 MB. It reads only the lyrics JSONL file, not the MIDI files or source Python code. Preparation includes language detection over the complete deduplicated eligible pool and can take several minutes. LDA then fits eight candidate models and one final model. Progress appears in the terminal. No Hugging Face token is required for this public dataset. Running again replaces generated analysis outputs.

To rerun the models without repeating language detection:

```bash
python src/person1_pipeline.py --reuse-cleaned
```

Use the full command after changing `config.json`. The shortcut refuses a changed configuration or source. `requirements-lock.txt` records the exact environment used for the supplied run; the smaller requirements.txt allows compatible installations on different systems. Different package versions can change numerical results slightly.

## What to open first

- `reports/FINAL_REPORT.md` — interpreted findings and limitations from the supplied run.
- `reports/findings.md` — automatically generated numerical summary.
- `reports/figures/` — six figures for EDA, model selection, topics, and genres.
- `notebooks/01_person1_results.ipynb` — optional guided results walkthrough; it reads supplied outputs and does not rerun training.
- `src/person1_pipeline.py` — commented, rerunnable implementation.
- `docs/EXPLANATION.md` — plain-language explanation and presentation talking points.

## Deliverables and team handoff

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

## Push to your team's GitHub repository

The supplied folder is a local clone with `origin` set to `https://github.com/tientle/lyrics-topic-modeling.git`. Nothing has been pushed. You need write access or a fork, and Git authentication (VS Code can prompt you to sign in). Never put a token into source files or a remote URL.

After reviewing the report, run in this folder:

```bash
git status
git switch -c kanan/person1-data-lda
git add .
git diff --cached --stat
git commit -m "Add Person 1 data preparation, EDA, and LDA analysis"
git push -u origin kanan/person1-data-lda
```

Then open the repository on GitHub and create a pull request if the team already has a default branch. At the time this folder was created, the remote was empty. If it is still empty, the first pushed branch can become the default, and there may be no base branch for a pull request. Your team can use that branch or create `main` from it in GitHub. If someone else has since added a `main` branch, fetch it and coordinate the merge before starting parallel work. Do not force-push.

If using an extracted ZIP instead of the supplied cloned folder, initialize Git first:

```bash
git init
git remote add origin https://github.com/tientle/lyrics-topic-modeling.git
```

Then use the branch/add/commit/push commands above. Adding collaborators requires the repository owner's permissions and their GitHub usernames; this project does not invite anyone automatically.

The 169 MB source archive, virtual environment, and model binaries are excluded by `.gitignore`. Shared CSVs and reports are included. Check `git diff --cached --stat` before committing. Dataset-derived content retains its source attribution and licensing; see `DATA_LICENSE.md`.

## Validation

```bash
python -m unittest discover -s tests -v
```

The tests check cleaning behavior, the NPMI calculation, and integrity of the generated handoff files (unique IDs, exact deduplication, artist-disjoint splits, complete joins, normalized topic probabilities, and genre means).
