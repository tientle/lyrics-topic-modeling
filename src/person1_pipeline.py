"""Kanan Gurbanov - data preparation, EDA, and LDA. Run from any directory.

No BERTopic, similarity system, or genre classifier is implemented here.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import itertools
import json
import os
from pathlib import Path
import platform
import re
import sys
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "reports/.mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from langdetect import DetectorFactory, detect_langs, LangDetectException
import numpy as np
import pandas as pd
import requests
from scipy import sparse
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

DetectorFactory.seed = 42
GENRE_MAP = {"pop": "pop", "rock": "rock", "country": "country", "rb": "r&b", "rap": "hip-hop"}
# Musical vocalizations, contraction fragments, and section labels; retain thematic words.
EXTRA_STOP = set("oh ooh oooh ah ahh la na yeah ye hey uh huh whoa woah chorus verse bridge intro outro instrumental repeat gonna wanna gotta ain don didn doesn ll ve re im ive youre thats cant wont wouldnt couldnt isnt wasnt lets just like know got really said say come".split())
STOP = set(ENGLISH_STOP_WORDS) | EXTRA_STOP


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def clean_lyrics(text):
    text = html.unescape(unicodedata.normalize("NFKC", str(text)))
    text = re.sub(r"\[[^\]\n]*\]", " ", text)  # [Chorus], [Verse 1], etc.
    text = re.sub(r"https?://\S+|\b\d*Embed\b", " ", text, flags=re.I)
    text = re.sub(r"(?im)^\s*(verse|chorus|bridge|intro|outro)\s*\d*\s*:\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).casefold()))


def lda_tokens(text):
    text = text.lower().replace("’", "'")
    # Drop apostrophes within contractions, then tokenize English alphabetic words.
    words = re.findall(r"[a-z]{3,}", text.replace("'", ""))
    return [w for w in words if w not in STOP]


def download(source, archive):
    if archive.exists() and digest(archive) == source["sha256"]:
        return
    url = f"https://huggingface.co/datasets/{source['dataset_id']}/resolve/{source['revision']}/{source['filename']}"
    print("Downloading the 169 MB Genius subset (no MIDI extraction)...", flush=True)
    temp = archive.with_suffix(".part")
    with requests.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        with temp.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                f.write(chunk)
    if digest(temp) != source["sha256"]:
        temp.unlink()
        raise ValueError("Dataset checksum mismatch; refusing changed input.")
    temp.replace(archive)


def prepare(cfg, archive, processed, reports):
    rows = []
    with zipfile.ZipFile(archive) as z:
        with z.open("Lyrics/genius_lyrics_cleaned_matches.jsonl") as f:
            for line_no, line in enumerate(f, 1):
                record = json.loads(line)
                if not isinstance(record, list) or len(record) != 3:
                    raise ValueError(f"Unexpected source schema on line {line_no}")
                _, midis, matches = record
                for match in matches:
                    rows.append({**match, "source_row": line_no, "midi_files": json.dumps(midis, ensure_ascii=False)})
    df = pd.DataFrame(rows).rename(columns={"tag": "source_genre"})
    expected = {"artist", "title", "lyrics", "source_genre", "year"}
    if not expected <= set(df.columns):
        raise ValueError(f"Missing source fields: {expected - set(df.columns)}")
    audit = []
    def record(stage, frame):
        audit.append({"stage": stage, "songs": len(frame)})
        print(f"{stage}: {len(frame):,}", flush=True)
    record("source_matches", df)
    df.groupby("source_genre").size().rename("source_matches").to_csv(reports / "source_genre_counts.csv")
    missing = df[list(expected)].isna().sum().rename("missing").to_frame()
    missing.to_csv(reports / "missing_values.csv")
    required = ["artist", "title", "lyrics", "source_genre"]
    df = df.dropna(subset=required).copy()
    df = df[df[required].apply(lambda c: c.astype(str).str.strip().ne("")).all(axis=1)].copy()
    record("required_fields_present", df)
    df["genre"] = df.source_genre.map(GENRE_MAP)
    df = df[df.genre.isin(cfg["genres"])].copy()
    record("selected_genres", df)
    df["lyrics_clean"] = df.lyrics.map(clean_lyrics)
    df["word_count"] = df.lyrics_clean.map(lambda s: len(re.findall(r"\b\w+\b", s)))
    df = df[df.word_count >= cfg["min_words"]].copy()
    record("minimum_lyric_length", df)
    df["lyric_hash"] = df.lyrics_clean.map(lambda s: hashlib.sha256(normalized(s).encode()).hexdigest())
    df["artist_key"] = df.artist.map(normalized)
    df["title_key"] = df.title.map(normalized)
    # Prefer the longest lyric version for repeated artist/title; retain a removal audit.
    df = df.sort_values(["word_count", "lyric_hash", "source_row"], ascending=[False, True, True])
    duplicate = df.duplicated(["artist_key", "title_key"])
    df.loc[duplicate, ["artist", "title", "genre", "source_row"]].to_csv(reports / "duplicate_artist_title.csv", index=False)
    df = df[~duplicate].copy()
    record("unique_artist_title", df)
    duplicate = df.duplicated("lyric_hash")
    df.loc[duplicate, ["artist", "title", "genre", "source_row"]].to_csv(reports / "duplicate_lyrics.csv", index=False)
    df = df[~duplicate].copy()
    record("unique_normalized_lyrics", df)
    def language(text):
        try:
            langs = detect_langs(text[:10000])
            return next((p.prob for p in langs if p.lang == "en"), 0.0)
        except LangDetectException:
            return 0.0
    print("Detecting language on all deduplicated eligible songs...", flush=True)
    df["english_probability"] = df.lyrics_clean.map(language)
    df = df[df.english_probability >= cfg["min_english_probability"]].copy()
    df["language"] = "en"
    record("english_filter", df)
    df["lda_text"] = df.lyrics_clean.map(lambda x: " ".join(lda_tokens(x)))
    df = df[df.lda_text.str.split().str.len() >= 10].copy()
    record("at_least_10_lda_tokens", df)
    counts = df.genre.value_counts().reindex(cfg["genres"], fill_value=0)
    counts.rename("eligible_songs").to_csv(reports / "eligible_genre_counts.csv")
    n = min(cfg["songs_per_genre_cap"], int(counts.min()))
    if n < 30:
        raise ValueError(f"Too few songs for balanced genre analysis: {counts.to_dict()}")
    df["song_id"] = ["song_" + hashlib.sha256(f"{a}|{t}|{h}".encode()).hexdigest()[:24]
                     for a, t, h in zip(df.artist_key, df.title_key, df.lyric_hash)]
    # Stable sort before sampling makes selection independent of source row ordering.
    df = pd.concat([g.sort_values("song_id").sample(n=n, random_state=cfg["seed"])
                    for _, g in df.groupby("genre", sort=True)]).sort_values("song_id").reset_index(drop=True)
    record("balanced_shared_sample", df)
    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg["validation_fraction"], random_state=cfg["seed"])
    train, valid = next(splitter.split(df, groups=df.artist_key))
    df["split"] = "train"
    df.loc[valid, "split"] = "validation"
    assert not set(df.loc[train, "artist_key"]) & set(df.loc[valid, "artist_key"])
    assert df.song_id.is_unique and df.lyric_hash.is_unique
    df["dataset_id"] = "asigalov61/Lyrics-MIDI-Dataset"
    df.to_csv(processed / "songs_clean.csv", index=False)
    df[["song_id", "genre", "artist_key", "split"]].to_csv(processed / "sample_manifest.csv", index=False)
    pd.DataFrame(audit).to_csv(reports / "cleaning_audit.csv", index=False)
    pd.crosstab(df.genre, df.split).to_csv(reports / "split_counts.csv")
    return df


def figure(name, figures):
    plt.tight_layout()
    plt.savefig(figures / name, dpi=170, bbox_inches="tight")
    plt.close()


def eda(df, reports, figures):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    original = pd.read_csv(reports / "source_genre_counts.csv").set_index("source_genre").source_matches
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    original.plot.bar(ax=axes[0], color="#466b9a", title="Original lyric matches")
    df.genre.value_counts().sort_index().plot.bar(ax=axes[1], color="#27958d", title="Balanced shared sample")
    for ax in axes:
        ax.set_ylabel("Songs / lyric matches"); ax.tick_params(axis="x", rotation=25)
    figure("01_genre_counts.png", figures)
    plt.figure(figsize=(9, 4))
    genres = sorted(df.genre.unique())
    plt.boxplot([df.loc[df.genre == g, "word_count"] for g in genres], tick_labels=genres, showfliers=False)
    plt.ylabel("Words per song (before LDA preprocessing)")
    plt.title("Lyric length by genre; outliers omitted from plot")
    figure("02_lyric_lengths.png", figures)
    freq = Counter(w for text in df.lda_text for w in text.split())
    pd.DataFrame(freq.most_common(), columns=["word", "count"]).to_csv(reports / "word_frequencies.csv", index=False)
    plt.figure(figsize=(9, 5))
    words, nums = zip(*freq.most_common(20))
    plt.barh(words[::-1], nums[::-1], color="#466b9a")
    plt.xlabel("Token occurrences"); plt.title("Most frequent words after LDA preprocessing")
    figure("03_word_frequencies.png", figures)
    df.groupby("genre").agg(songs=("song_id", "size"), artists=("artist_key", "nunique"),
                            mean_words=("word_count", "mean"), median_words=("word_count", "median")).to_csv(reports / "eda_by_genre.csv")
    df.groupby(["genre", "artist"]).size().rename("songs").sort_values(ascending=False).to_csv(reports / "artist_representation.csv")


def vectorizer(cfg):
    # lda_text is already tokenized; counts, not TF-IDF, are used by LDA.
    return CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           min_df=cfg["min_df"], max_df=cfg["max_df"], max_features=cfg["max_features"])


def topic_metrics(model, matrix, top_n):
    """Document-level NPMI, not sliding-window c_v. Unseen word pairs score -1."""
    binary = (matrix > 0).astype(np.float64)
    n = matrix.shape[0]
    dfs = np.asarray(binary.sum(axis=0)).ravel()
    topics = np.argsort(model.components_, axis=1)[:, -top_n:][:, ::-1]
    scores = []
    for words in topics:
        co = (binary[:, words].T @ binary[:, words]).toarray()
        pairs = []
        for i, j in itertools.combinations(range(len(words)), 2):
            pxy = co[i, j] / n
            if pxy == 0:
                pairs.append(-1.0)
            elif pxy >= 1:
                pairs.append(0.0)
            else:
                pairs.append(float(np.log(pxy / ((dfs[words[i]] / n) * (dfs[words[j]] / n))) / -np.log(pxy)))
        scores.append(float(np.mean(pairs)))
    diversity = len(set(topics.ravel())) / topics.size
    return float(np.mean(scores)), float(diversity), scores, topics


def fit_model(k, seed, cfg, x):
    model = LatentDirichletAllocation(n_components=k, max_iter=cfg["max_iter"],
                learning_method="batch", random_state=seed, n_jobs=1, evaluate_every=-1)
    return model.fit(x)


def model_lda(df, cfg, processed, reports, figures, models):
    train = df.split.eq("train").to_numpy(); valid = ~train
    vec = vectorizer(cfg)
    xt = vec.fit_transform(df.loc[train, "lda_text"])
    xv = vec.transform(df.loc[valid, "lda_text"])
    train_nonzero = np.asarray(xt.sum(axis=1)).ravel() > 0
    valid_nonzero = np.asarray(xv.sum(axis=1)).ravel() > 0
    xt = xt[train_nonzero]; xv = xv[valid_nonzero]
    if xv.shape[0] < 10:
        raise ValueError("Insufficient validation documents after vocabulary filtering.")
    trials, stability, candidate_models = [], [], {}
    for k in cfg["topic_counts"]:
        if k >= min(xt.shape):
            raise ValueError("Topic count is too large for the training matrix.")
        fitted = []
        for seed in cfg["model_seeds"]:
            print(f"Fitting LDA: K={k}, seed={seed}, training songs={xt.shape[0]}", flush=True)
            model = fit_model(k, seed, cfg, xt)
            coherence, diversity, _, _ = topic_metrics(model, xv, cfg["top_words"])
            trials.append({"n_topics": k, "seed": seed, "validation_npmi": coherence,
                           "topic_diversity": diversity, "validation_perplexity": float(model.perplexity(xv))})
            fitted.append(model)
            candidate_models[k, seed] = model
        sim = cosine_similarity(fitted[0].components_, fitted[1].components_)
        r, c = linear_sum_assignment(-sim)
        stability.append({"n_topics": k, "matched_cosine_stability": float(sim[r, c].mean())})
    results = pd.DataFrame(trials)
    results.to_csv(reports / "lda_experiments.csv", index=False)
    summary = results.groupby("n_topics").agg(mean_npmi=("validation_npmi", "mean"),
                    sd_npmi=("validation_npmi", "std"), mean_diversity=("topic_diversity", "mean"),
                    mean_perplexity=("validation_perplexity", "mean")).reset_index()
    summary = summary.merge(pd.DataFrame(stability), on="n_topics")
    summary.to_csv(reports / "model_comparison.csv", index=False)
    # Highest mean validation NPMI, then diversity, then smaller K. Exploratory selection.
    selected = summary.sort_values(["mean_npmi", "mean_diversity", "n_topics"], ascending=[False, False, True]).iloc[0]
    k = int(selected.n_topics)
    selected_seed = int(results[results.n_topics.eq(k)].sort_values(["validation_npmi", "seed"], ascending=[False, True]).iloc[0].seed)
    joblib.dump({"vectorizer": vec, "lda": candidate_models[k, selected_seed]}, models / "lda_validation.joblib")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].errorbar(summary.n_topics, summary.mean_npmi, yerr=summary.sd_npmi, marker="o", capsize=4)
    axes[0].set_ylabel("Validation document NPMI (higher better)")
    axes[1].plot(summary.n_topics, summary.mean_perplexity, "o-"); axes[1].set_ylabel("Validation perplexity (lower better)")
    axes[2].plot(summary.n_topics, summary.matched_cosine_stability, "o-"); axes[2].set_ylabel("Seed stability: matched cosine")
    for ax in axes: ax.set_xlabel("Number of topics")
    figure("04_model_selection.png", figures)
    print(f"Selected K={k}; refitting on the full sample for descriptive analysis.", flush=True)
    final_vec = vectorizer(cfg)
    x = final_vec.fit_transform(df.lda_text)
    nonzero = np.asarray(x.sum(axis=1)).ravel() > 0
    model = fit_model(k, selected_seed, cfg, x[nonzero])
    theta = np.full((len(df), k), np.nan)
    theta[nonzero] = model.transform(x[nonzero])
    assert np.allclose(theta[nonzero].sum(axis=1), 1, atol=1e-6)
    vocab = final_vec.get_feature_names_out()
    _, _, coherence, indices = topic_metrics(model, x[nonzero], cfg["top_words"])
    topic_rows = [{"topic_id": i, "suggested_label": " / ".join(vocab[words[:3]]),
                   "top_words": ", ".join(vocab[words]), "corpus_document_npmi": coherence[i],
                   "human_label": "", "interpretation_notes": ""} for i, words in enumerate(indices)]
    pd.DataFrame(topic_rows).to_csv(reports / "topics.csv", index=False)
    cols = [f"topic_{i:02d}" for i in range(k)]
    assignments = df[["song_id", "artist", "title", "genre", "split"]].copy()
    assignments[cols] = theta
    assignments["model_status"] = np.where(nonzero, "modeled", "empty_vocabulary")
    assignments["dominant_topic"] = pd.Series(np.where(nonzero, np.nan_to_num(theta).argmax(axis=1), np.nan)).astype("Int64")
    assignments["dominant_probability"] = np.where(nonzero, np.nan_to_num(theta).max(axis=1), np.nan)
    assignments.to_csv(processed / "lda_song_topics.csv", index=False)
    reps = []
    for i, col in enumerate(cols):
        subset = assignments[assignments.model_status.eq("modeled")].nlargest(5, col)
        for rank, (_, row) in enumerate(subset.iterrows(), 1):
            reps.append({"topic_id": i, "rank": rank, "song_id": row.song_id, "artist": row.artist,
                         "title": row.title, "genre": row.genre, "topic_probability": row[col]})
    pd.DataFrame(reps).to_csv(reports / "representative_songs.csv", index=False)
    means = assignments.groupby("genre")[cols].mean()
    means.to_csv(reports / "genre_topic_means.csv")
    dominant = pd.crosstab(assignments.genre, assignments.dominant_topic, normalize="index")
    dominant.to_csv(reports / "genre_dominant_topic_shares.csv")
    fig, ax = plt.subplots(figsize=(max(8, k), 4))
    im = ax.imshow(means, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_yticks(range(len(means)), means.index)
    ax.set_xticks(range(k), [f"Topic {i}" for i in range(k)])
    for r in range(len(means)):
        for c in range(k):
            ax.text(c, r, f"{means.iloc[r,c]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="Mean topic probability")
    ax.set_title("LDA topic mixtures across genres (descriptive full-sample fit)")
    figure("05_genre_topics.png", figures)
    fig, axes = plt.subplots((k+1)//2, 2, figsize=(12, 2.7*((k+1)//2)))
    for i, ax in enumerate(np.asarray(axes).ravel()):
        if i >= k: ax.axis("off"); continue
        words = indices[i][:8][::-1]
        weights = model.components_[i, words] / model.components_[i].sum()
        ax.barh(vocab[words], weights, color="#27958d"); ax.set_title(f"Topic {i}")
        ax.set_xlabel("Word probability within topic")
    figure("06_topic_words.png", figures)
    joblib.dump({"vectorizer": final_vec, "lda": model}, models / "lda_final.joblib")
    sparse.save_npz(models / "document_term_matrix.npz", x)
    pd.DataFrame({"term_id": range(len(vocab)), "term": vocab}).to_csv(models / "vocabulary.csv", index=False)
    df[["song_id"]].to_csv(models / "matrix_song_order.csv", index=False)
    pd.DataFrame(model.components_ / model.components_.sum(axis=1, keepdims=True), columns=vocab).to_csv(models / "topic_word_probabilities.csv", index_label="topic_id")
    run = {"selected_k": k, "selected_seed": selected_seed, "songs": len(df), "modeled_songs": int(nonzero.sum()),
           "vocabulary_size": len(vocab), "train_nonzero": int(train_nonzero.sum()), "validation_nonzero": int(valid_nonzero.sum()),
           "train_empty": int((~train_nonzero).sum()), "validation_empty": int((~valid_nonzero).sum()),
           "selection": "Highest mean artist-disjoint validation document NPMI across two seeds; diversity and smaller K break ties.",
           "selected_validation_metrics": selected.to_dict(), "config": cfg,
           "cleaned_csv_sha256": digest(processed / "songs_clean.csv"),
           "python": platform.python_version(), "sklearn": sklearn.__version__}
    save_json(run, reports / "run_metadata.json")
    return run


def write_summary(df, run, reports):
    means = pd.read_csv(reports / "genre_topic_means.csv", index_col=0)
    lines = ["# Person 1: Data Preparation and LDA", "", "Owner: Kanan Gurbanov", "",
        "## Actual run", "",
        f"The balanced English-language sample contains {len(df):,} songs from {df.artist_key.nunique():,} normalized artist names, across five genres ({len(df)//5:,} per genre).",
        f"LDA selected {run['selected_k']} topics from the configured grid. The final vocabulary has {run['vocabulary_size']:,} words.",
        "The selection score uses an artist-disjoint validation partition. The final model is refitted on all sampled songs for descriptive genre analysis; its outputs are not independent test results.", "",
        "## Genre patterns", ""]
    for genre, row in means.iterrows():
        leaders = row.nlargest(2)
        lines.append(f"- {genre}: highest mean weights are " + ", ".join(f"{c} ({v:.3f})" for c, v in leaders.items()) + ".")
    lines += ["", "Topic IDs are local to this final model. Consult topics.csv and representative_songs.csv to interpret them; automatic keyword labels are provisional.", "",
        "## Limits", "", "This is a MIDI-matched subset, not a representative sample of all music. Balancing changes natural genre prevalence. Source tags are coarse single labels; hip-hop maps from rap and R&B from rb. English language detection can reject slang or mixed-language lyrics. Exact lyric and artist/title deduplication does not remove every near-duplicate or cover. Repeated choruses remain and can affect topics. Songs by prolific artists remain correlated. Word-based LDA loses context, word order, irony, and negation. Document NPMI depends on corpus and vocabulary and is not human interpretability. Two seeds give a limited stability check. No causal or statistical significance claim is made.", "",
        "## Team handoff", "", "Use data/processed/songs_clean.csv for the same songs and song_id keys. BERTopic and similarity work should start from lyrics_clean, not lda_text. LDA probabilities are in data/processed/lda_song_topics.csv. Keep sample_manifest.csv unchanged for model comparison. See docs/DATA_DICTIONARY.md and docs/METHODOLOGY.md."]
    (reports / "findings.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--reuse-cleaned", action="store_true", help="Skip preparation; reuse existing shared sample (must match config/source)")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if len(cfg["model_seeds"]) != 2: raise ValueError("Exactly two model seeds are required for the stability calculation.")
    processed, reports, figures, models = [ROOT / p for p in ["data/processed", "reports", "reports/figures", "models"]]
    for p in [processed, reports, figures, models, ROOT / "data/raw"]: p.mkdir(parents=True, exist_ok=True)
    source = json.loads((ROOT / "dataset_source.json").read_text())
    signature = {"source": source, "config": cfg}
    if args.reuse_cleaned:
        if json.loads((processed / "preparation_signature.json").read_text()) != signature:
            raise ValueError("Configuration/source changed; run without --reuse-cleaned.")
        df = pd.read_csv(processed / "songs_clean.csv")
    else:
        archive = ROOT / "data/raw/lyrics-midi-genius.zip"
        download(source, archive)
        df = prepare(cfg, archive, processed, reports)
        save_json(signature, processed / "preparation_signature.json")
    eda(df, reports, figures)
    run = model_lda(df, cfg, processed, reports, figures, models)
    write_summary(df, run, reports)
    print("Complete. Read reports/findings.md and open reports/figures/.", flush=True)

if __name__ == "__main__":
    main()
