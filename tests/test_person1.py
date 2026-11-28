"""Meaningful checks of cleaning, metric math, and exported research artifacts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import person1_pipeline as p
import numpy as np
import pandas as pd
from scipy import sparse


class UnitChecks(unittest.TestCase):
    def test_cleanup_preserves_readable_lyrics(self):
        result = p.clean_lyrics("[Chorus]\nLove &amp; hope\nhttps://example.com 12Embed")
        self.assertEqual(result, "Love & hope")
        self.assertEqual(p.normalized("HÉLLO—World!"), p.normalized("héllo world"))

    def test_lda_tokens_drop_noise_keep_theme(self):
        self.assertEqual(p.lda_tokens("[chorus] OH love heart yeah"), ["love", "heart"])

    def test_document_npmi_independent_pair(self):
        model = SimpleNamespace(components_=np.array([[2., 1.]]))
        x = sparse.csr_matrix([[1, 1], [1, 0], [0, 1], [0, 0]])
        score, diversity, _, _ = p.topic_metrics(model, x, 2)
        self.assertAlmostEqual(score, 0.0)
        self.assertAlmostEqual(diversity, 1.0)

    def test_document_npmi_absent_pair(self):
        model = SimpleNamespace(components_=np.array([[2., 1.]]))
        score, _, _, _ = p.topic_metrics(model, sparse.csr_matrix([[1, 0], [0, 1]]), 2)
        self.assertEqual(score, -1.0)


class ExportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "data/processed/songs_clean.csv"
        if not path.exists():
            raise unittest.SkipTest("Run the pipeline first to validate exports")
        cls.df = pd.read_csv(path)
        cls.assign = pd.read_csv(ROOT / "data/processed/lda_song_topics.csv")
        cls.manifest = pd.read_csv(ROOT / "data/processed/sample_manifest.csv")
        cls.metadata = json.loads((ROOT / "reports/run_metadata.json").read_text())

    def test_sample_and_identity(self):
        d = self.df
        self.assertTrue(d.song_id.is_unique)
        self.assertTrue(d.lyric_hash.is_unique)
        self.assertFalse(d.duplicated(["artist_key", "title_key"]).any())
        self.assertEqual(d.genre.nunique(), 5)
        self.assertEqual(d.genre.value_counts().nunique(), 1)
        self.assertTrue((d.word_count >= self.metadata['config']['min_words']).all())
        self.assertTrue((d.english_probability >= self.metadata['config']['min_english_probability']).all())
        self.assertEqual(p.digest(ROOT / "data/processed/songs_clean.csv"), self.metadata['cleaned_csv_sha256'])

    def test_artist_split_and_manifest(self):
        train = set(self.df.loc[self.df.split.eq("train"), "artist_key"])
        valid = set(self.df.loc[self.df.split.eq("validation"), "artist_key"])
        self.assertFalse(train & valid)
        self.assertTrue(train and valid)
        pd.testing.assert_frame_equal(self.df[self.manifest.columns], self.manifest)

    def test_join_probabilities_and_dominant_topics(self):
        d = self.assign
        self.assertTrue(d.song_id.is_unique)
        self.assertEqual(set(d.song_id), set(self.df.song_id))
        cols = [c for c in d if c.startswith("topic_")]
        self.assertEqual(len(cols), self.metadata['selected_k'])
        ok = d.model_status.eq("modeled")
        weights = d.loc[ok, cols].to_numpy()
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(((weights >= 0) & (weights <= 1)).all())
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(weights.argmax(axis=1), d.loc[ok, "dominant_topic"])
        np.testing.assert_allclose(weights.max(axis=1), d.loc[ok, "dominant_probability"])
        self.assertTrue(d.loc[~ok, cols].isna().all().all())
        actual = d.groupby("genre")[cols].mean()
        expected = pd.read_csv(ROOT / "reports/genre_topic_means.csv", index_col=0)
        np.testing.assert_allclose(actual, expected)

    def test_matrix_rows_and_representatives(self):
        if not (ROOT / "models/document_term_matrix.npz").exists():
            self.skipTest("Rebuild local models to check matrix exports")
        x = sparse.load_npz(ROOT / "models/document_term_matrix.npz")
        order = pd.read_csv(ROOT / "models/matrix_song_order.csv")
        vocab = pd.read_csv(ROOT / "models/vocabulary.csv")
        self.assertEqual(x.shape, (len(self.df), len(vocab)))
        self.assertEqual(order.song_id.tolist(), self.df.song_id.tolist())
        reps = pd.read_csv(ROOT / "reports/representative_songs.csv")
        self.assertTrue(set(reps.song_id) <= set(self.df.song_id))
        self.assertEqual(len(reps), self.metadata['selected_k'] * 5)


if __name__ == "__main__":
    unittest.main()
