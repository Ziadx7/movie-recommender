"""Run with:  python -m unittest discover -s tests -v     (or: pytest)"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader import clean_text, load_raw, names_from_json  # noqa: E402
from evaluate import GroundTruth, classification_metrics, jaccard, per_query_metrics  # noqa: E402
from recommender import VERSIONS, MovieRecommender, stem_word  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "tmdb_5000_movies.csv")


class TestHelpers(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(clean_text("Hello, World! 123"), "hello world")

    def test_names_from_json(self):
        self.assertEqual(names_from_json('[{"id": 1, "name": "Action"}]'), ["Action"])
        self.assertEqual(names_from_json("not a list"), [])
        self.assertEqual(names_from_json(float("nan")), [])

    def test_stem(self):
        self.assertEqual(stem_word("toys"), "toy")
        self.assertEqual(stem_word("aliens"), "alien")
        self.assertEqual(stem_word("running"), "run")

    def test_jaccard(self):
        self.assertAlmostEqual(jaccard(["a", "b"], ["b", "c"]), 1 / 3)
        self.assertEqual(jaccard([], []), 0.0)


class TestLoader(unittest.TestCase):
    def test_load_small_dataset(self):
        df = load_raw(DATA)
        self.assertEqual(len(df), 4799)                  # 4 movies without overview removed
        self.assertTrue({"title", "genres_list", "year", "vote_count"} <= set(df.columns))

    def test_large_format_is_detected(self):
        """Builds a tiny file in the 'The Movies Dataset' format (string ids, bad row)."""
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame({
                "belongs_to_collection": [None, None, None],
                "imdb_id": ["tt1", "tt2", "tt3"],
                "id": ["1", "2", "1997-08-20"],            # last row is corrupted
                "title": ["A", "B", "C"], "overview": ["x y", "z w", "q"],
                "tagline": [None, "t", None],
                "genres": ['[{"id": 1, "name": "Drama"}]'] * 3,
                "release_date": ["2000-01-01", "2001-01-01", None],
                "popularity": ["1.5", "2", "3"], "vote_average": [5, 6, 7], "vote_count": [10, 20, 30],
            }).to_csv(os.path.join(d, "movies_metadata.csv"), index=False)
            pd.DataFrame({"id": [1, 2], "keywords": ['[{"id": 9, "name": "space war"}]'] * 2}
                         ).to_csv(os.path.join(d, "keywords.csv"), index=False)
            df = load_raw(os.path.join(d, "movies_metadata.csv"))
            self.assertEqual(len(df), 2)                   # corrupted row dropped
            self.assertEqual(df.loc[0, "keywords_list"], ["space war"])


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = load_raw(DATA)
        cls.models = {v: MovieRecommender(df=df, config=v) for v in VERSIONS}

    def test_title_mode_excludes_itself(self):
        for name, m in self.models.items():
            res, msg = m.recommend("Avatar")
            self.assertEqual(len(res), 3, name)
            self.assertNotIn("Avatar", [r["title"] for r in res], name)
            self.assertIn("Title mode", msg)

    def test_misspelled_title(self):
        res, msg = self.models["advanced"].recommend("avatr")
        self.assertIn("'Avatar'", msg)

    def test_text_mode_and_sorted_scores(self):
        res, msg = self.models["basic"].recommend("a detective investigates a murder in a small town")
        self.assertIn("Text mode", msg)
        scores = [r["score"] for r in res]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 < s <= 1 for s in scores))

    def test_forced_modes(self):
        m = self.models["improved"]
        self.assertIn("Text mode", m.recommend("Avatar", mode="text")[1])
        self.assertEqual(m.recommend("zzzzqqq nothing", mode="title")[0], [])

    def test_empty_and_nonsense_input(self):
        m = self.models["advanced"]
        self.assertEqual(m.recommend("   ")[0], [])
        self.assertEqual(m.recommend("!!! 123")[0], [])
        self.assertEqual(m.recommend("qwertyuiop asdfghjkl")[0], [])

    def test_filters(self):
        m = self.models["improved"]
        res, _ = m.recommend("a funny story about a family", genre="Animation", min_year=2005)
        self.assertTrue(res)
        for r in res:
            self.assertIn("Animation", r["genres"])
            self.assertGreaterEqual(r["year"], 2005)

    def test_top_k(self):
        res, _ = self.models["advanced"].recommend("Toy Story", top_k=7)
        self.assertEqual(len(res), 7)
        self.assertEqual(len({r["title"] for r in res}), 7)

    def test_known_results(self):
        titles = [r["title"] for r in self.models["improved"].recommend("The Dark Knight Rises")[0]]
        self.assertIn("The Dark Knight", titles)
        titles = [r["title"] for r in self.models["advanced"].recommend("spaceship battle")[0]]
        self.assertTrue(titles)

    def test_shared_keywords_not_empty_in_title_mode(self):
        res, _ = self.models["advanced"].recommend("Toy Story")
        self.assertTrue(res[0]["shared_keywords"])


class TestMetrics(unittest.TestCase):
    def test_perfect_and_zero_ranking(self):
        df = pd.DataFrame({"genres_list": [["A"], ["A"], ["B"], ["A"]]})
        gt = GroundTruth(df)
        jac = gt.jaccard_all(0)
        good = per_query_metrics([1, 3, 2], jac, 0, [2])
        self.assertEqual(good["P@2"], 1.0)
        self.assertEqual(good["MRR"], 1.0)
        bad = per_query_metrics([2], jac, 0, [1])
        self.assertEqual(bad["P@1"], 0.0)

    def test_classification_metrics(self):
        m = classification_metrics([{"A"}, {"B"}], [{"A"}, {"A"}])
        self.assertEqual(m["Accuracy"], 0.5)
        self.assertAlmostEqual(m["Precision_micro"], 0.5)
        self.assertAlmostEqual(m["Recall_micro"], 0.5)


if __name__ == "__main__":
    unittest.main()
