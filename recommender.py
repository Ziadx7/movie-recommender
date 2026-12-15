"""
recommender.py
Content-Based Movie Recommender (Project 11)

Basic idea
    1. Turn every movie description into a TF-IDF vector.
    2. Turn the user input (a title or free text) into a vector in the same space.
    3. Cosine similarity tells us which movies are closest.
    4. Return the top-k + similarity score + shared keywords.

Three ready-made versions (see VERSIONS) and an ablation list (see ABLATION)
so that every improvement can be measured on its own.
"""

import difflib
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from data_loader import clean_text, default_data_path, load_raw, names_from_json  # noqa: F401


# ---------------------------------------------------------------
# 1) Configuration of a version
# ---------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str = "basic"
    use_tagline: bool = False
    use_keywords: bool = False
    use_genres: bool = False        # genres are written twice in the text so they weigh more
    ngram_max: int = 1              # 2 = also use word pairs such as "space war"
    sublinear_tf: bool = False      # 1 + log(tf): a word repeated 10 times is not 10x more important
    min_df: int = 1                 # ignore words that appear in fewer than min_df movies
    stem: bool = False              # toys -> toy, aliens -> alien
    lsa_dim: int = 0                # >0 adds a "meaning" vector (LSA) next to TF-IDF
    lsa_weight: float = 0.4         # share of the LSA similarity in the final similarity
    quality_weight: float = 0.0     # >0 favours well-rated movies among close candidates
    mmr_lambda: float = 1.0         # <1 reduces near-duplicates (sequels) in the top-k
    pool: int = 30                  # candidates considered by quality re-ranking / diversity


VERSIONS = {
    # What the first submission did
    "basic": Config("basic"),
    # Second submission: richer text
    "improved": Config("improved", use_tagline=True, use_keywords=True, use_genres=True),
    # New: every weakness listed in the report gets a fix
    "advanced": Config("advanced", use_tagline=True, use_keywords=True, use_genres=True,
                       ngram_max=2, sublinear_tf=True, min_df=2, stem=True,
                       lsa_dim=150, lsa_weight=0.4, quality_weight=0.2,
                       mmr_lambda=0.85),
}

# Ablation: genres are NOT in the text, so the genre-based evaluation has no leakage.
_A0 = Config("A0 overview only")
_A1 = replace(_A0, name="A1 + tagline + keywords", use_tagline=True, use_keywords=True)
_A2 = replace(_A1, name="A2 + word pairs, sublinear tf, min_df", ngram_max=2,
              sublinear_tf=True, min_df=2)
_A3 = replace(_A2, name="A3 + stemming", stem=True)
_A4 = replace(_A3, name="A4 + LSA (meaning)", lsa_dim=150, lsa_weight=0.4)
_A5 = replace(_A4, name="A5 + quality re-ranking", quality_weight=0.2)
_A6 = replace(_A5, name="A6 + diversity (MMR)", mmr_lambda=0.85)
ABLATION = [_A0, _A1, _A2, _A3, _A4, _A5, _A6]


# ---------------------------------------------------------------
# 2) Text processing
# ---------------------------------------------------------------
@lru_cache(maxsize=200_000)
def stem_word(w):
    """A very small suffix stripper (no extra library needed).
    The old "-ly" rule was removed: it turned "family" into "fami" while "families"
    became "family", so the two never matched (and "Family" is a genre)."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("sses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    return w


def make_analyzer(stem, ngram_max):
    """Returns a function: cleaned text -> list of words (and word pairs)."""
    def analyze(doc):
        tokens = [t for t in doc.split() if len(t) > 1 and t not in ENGLISH_STOP_WORDS]
        if stem:
            tokens = [stem_word(t) for t in tokens]
        grams = list(tokens)
        if ngram_max >= 2:
            grams += [a + " " + b for a, b in zip(tokens, tokens[1:])]
        return grams
    return analyze


def build_text(df, cfg):
    """One string per movie, built from the fields chosen by the version."""
    text = df["overview"]
    if cfg.use_tagline:
        text = text + " " + df["tagline"]
    if cfg.use_genres:
        text = text + " " + df["genres_list"].apply(lambda g: " ".join(g) + " " + " ".join(g))
    if cfg.use_keywords:
        text = text + " " + df["keywords_list"].apply(" ".join)
    return text.apply(clean_text)


# ---------------------------------------------------------------
# 3) The recommender
# ---------------------------------------------------------------
class MovieRecommender:
    def __init__(self, csv_path=None, use_metadata=None, config=None, df=None):
        """
        config       : a Config, or the name of a version ("basic", "improved", "advanced")
        use_metadata : old argument kept for compatibility (False=basic, True=improved)
        df           : an already loaded table (used by tests / evaluation)
        """
        if config is None:
            config = "improved" if use_metadata in (None, True) else "basic"
        self.cfg = VERSIONS[config] if isinstance(config, str) else config

        if df is None:
            df = load_raw(csv_path or default_data_path())
        self.df = df.reset_index(drop=True).copy()
        self.df["text"] = build_text(self.df, self.cfg)

        # ---- TF-IDF: each movie -> a vector of word weights
        self.vectorizer = TfidfVectorizer(
            analyzer=make_analyzer(self.cfg.stem, self.cfg.ngram_max),
            sublinear_tf=self.cfg.sublinear_tf, min_df=self.cfg.min_df, dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform(self.df["text"])
        self.words = self.vectorizer.get_feature_names_out()

        # stem -> most frequent real word (so shared keywords are readable)
        self.surface = {}
        if self.cfg.stem:
            counts = defaultdict(Counter)
            for t in " ".join(self.df["text"]).split():
                if len(t) > 1 and t not in ENGLISH_STOP_WORDS:
                    counts[stem_word(t)][t] += 1
            self.surface = {s: c.most_common(1)[0][0] for s, c in counts.items()}

        # ---- LSA: a short dense vector that can link "spaceship" and "starship"
        self.lsa = None
        if self.cfg.lsa_dim > 0:
            dim = min(self.cfg.lsa_dim, self.matrix.shape[1] - 1, self.matrix.shape[0] - 1)
            if dim >= 2:
                self.svd = TruncatedSVD(n_components=dim, random_state=42)
                self.lsa = normalize(self.svd.fit_transform(self.matrix)).astype(np.float32)

        # ---- quality score 0..1 (IMDB "weighted rating", turned into a percentile)
        self.quality = self._quality_scores()

        # ---- lookups
        self.title_to_index = {}
        for i, t in enumerate(self.df["title"]):
            self.title_to_index.setdefault(t.lower(), i)     # first one wins for duplicate titles
        # titles grouped by length: fuzzy matching only looks at similar lengths
        self._titles_by_len = defaultdict(list)
        for t in self.title_to_index:
            self._titles_by_len[len(t)].append(t)
        self._genre_sets = [set(g) for g in self.df["genres_list"]]
        self._genre_masks = {}                               # genre -> bool array (built on demand)
        self._years = self.df["year"].fillna(0).values

    # ---------- quality ----------
    def _quality_scores(self):
        v = self.df["vote_count"].values.astype(float)
        r = self.df["vote_average"].values.astype(float)
        c = np.average(r, weights=np.maximum(v, 1))
        m = max(np.percentile(v, 75), 1)
        wr = (v / (v + m)) * r + (m / (v + m)) * c
        return pd.Series(wr).rank(pct=True).values.astype(np.float32)

    # ---------- title lookup ----------
    def find_title(self, query):
        """Return the row of the best matching title, or None."""
        q = query.strip().lower()
        if not q:
            return None
        if q in self.title_to_index:                                   # exact match
            return self.title_to_index[q]
        if len(q) > 60:                                                # too long to be a title
            return None
        candidates = [t for n in range(len(q) - 4, len(q) + 5)
                      for t in self._titles_by_len.get(n, ())]
        close = difflib.get_close_matches(q, candidates, n=1, cutoff=0.75)
        return self.title_to_index[close[0]] if close else None        # similar spelling

    def _genre_mask(self, genre):
        if genre not in self._genre_masks:
            self._genre_masks[genre] = np.array([genre in g for g in self._genre_sets])
        return self._genre_masks[genre]

    # ---------- shared keywords ----------
    def _show(self, feature):
        return " ".join(self.surface.get(p, p) for p in feature.split(" "))

    def shared_keywords(self, query_vec, movie_index, top_n=5):
        """Words that appear in BOTH the query and the movie.
        The more weight they have in both, the higher they rank."""
        both = query_vec.multiply(self.matrix[movie_index]).tocoo()
        pairs = sorted(zip(both.data, both.col), reverse=True)
        chosen = []
        for _, col in pairs:
            feat = self.words[col]
            chosen.append(feat)
            if len(chosen) >= top_n * 2:
                break
        pairs_chosen = [f for f in chosen if " " in f]
        # drop a single word if it is already inside a chosen word pair
        out = [f for f in chosen if " " in f or not any(f in p.split(" ") for p in pairs_chosen)]
        return [self._show(f) for f in out[:top_n]]

    # ---------- core ranking (used by recommend() and by evaluate.py) ----------
    def _similarity(self, query_vec, query_lsa):
        sim = (self.matrix @ query_vec.T).toarray().ravel()            # cosine (rows are unit length)
        if self.lsa is not None:
            lsa_sim = np.clip(self.lsa @ query_lsa, 0, None)
            sim = (1 - self.cfg.lsa_weight) * sim + self.cfg.lsa_weight * lsa_sim
        return sim

    def rank(self, query_vec, query_lsa=None, k=3, exclude=None, mask=None):
        """Return [(row, similarity), ...] with the k best movies.
        With quality re-ranking / MMR the ORDER follows the re-ranked value, but the number
        returned is still the plain similarity, so it may not decrease down the list."""
        sim = self._similarity(query_vec, query_lsa)
        if exclude is not None:
            sim[exclude] = -1
        if mask is not None:
            sim[~mask] = -1

        cfg = self.cfg
        if cfg.quality_weight == 0 and cfg.mmr_lambda >= 1:
            top = np.argpartition(-sim, min(k, len(sim) - 1))[:k]
            top = top[np.argsort(-sim[top])]
            return [(int(i), float(sim[i])) for i in top if sim[i] > 0]

        # candidate pool -> re-rank by quality -> pick with diversity
        n = min(max(cfg.pool, k), len(sim) - 1)
        pool = np.argpartition(-sim, n)[:n]
        pool = pool[sim[pool] > 0]
        if len(pool) == 0:
            return []
        rel = sim[pool] * (1 - cfg.quality_weight + cfg.quality_weight * self.quality[pool])
        chosen = []
        if cfg.mmr_lambda < 1:
            between = (self.matrix[pool] @ self.matrix[pool].T).toarray()
            left = list(range(len(pool)))
            while left and len(chosen) < k:
                if not chosen:
                    best = max(left, key=lambda j: rel[j])
                else:
                    best = max(left, key=lambda j: cfg.mmr_lambda * rel[j]
                               - (1 - cfg.mmr_lambda) * between[j, chosen].max())
                chosen.append(best)
                left.remove(best)
        else:
            chosen = list(np.argsort(-rel)[:k])
        return [(int(pool[j]), float(sim[pool[j]])) for j in chosen]

    def query_from_row(self, row):
        lsa = self.lsa[row] if self.lsa is not None else None
        return self.matrix[row], lsa

    def query_from_text(self, text):
        vec = self.vectorizer.transform([clean_text(text)])
        vec = normalize(vec)
        lsa = None
        if self.lsa is not None and vec.nnz > 0:
            lsa = normalize(self.svd.transform(vec))[0].astype(np.float32)
        return vec, lsa

    # ---------- main function ----------
    def recommend(self, user_input, top_k=3, genre=None, min_year=None, mode="auto"):
        """user_input: a movie title OR free text.
        mode: "auto" (detect), "title" or "text".
        Returns (list_of_results, mode_message)."""
        row = self.find_title(user_input) if mode in ("auto", "title") else None

        if row is not None:
            message = f"Title mode: movies similar to '{self.df.loc[row, 'title']}'"
            query_vec, query_lsa = self.query_from_row(row)
        else:
            if mode == "title":
                return [], "Title not found. Try 'Text' mode to describe what you like."
            message = "Text mode: movies matching your description"
            query_vec, query_lsa = self.query_from_text(user_input)
            if query_vec.nnz == 0:
                return [], "No useful words were found in your input."

        mask = np.ones(len(self.df), dtype=bool)
        if genre:
            mask &= self._genre_mask(genre)
        if min_year:
            mask &= self._years >= min_year

        found = self.rank(query_vec, query_lsa, k=top_k, exclude=row, mask=mask)
        results = []
        for i, score in found:
            results.append({
                "title": self.df.loc[i, "title"],
                "year": None if pd.isna(self.df.loc[i, "year"]) else int(self.df.loc[i, "year"]),
                "genres": self.df.loc[i, "genres_list"],
                "score": round(score, 3),
                "vote_average": float(self.df.loc[i, "vote_average"]),
                "shared_keywords": self.shared_keywords(query_vec, i),
                "overview": self.df.loc[i, "overview"],
            })
        return results, message

    def all_genres(self):
        return sorted({g for lst in self.df["genres_list"] for g in lst})


# ---------------------------------------------------------------
# 4) Quick test from the terminal:  python recommender.py [version]
# ---------------------------------------------------------------
if __name__ == "__main__":
    import sys
    version = sys.argv[1] if len(sys.argv) > 1 else "advanced"
    model = MovieRecommender(config=version)
    print(f"Version: {version}   movies: {len(model.df)}   vocabulary: {len(model.words)}")
    while True:
        text = input("\nEnter a movie title or a description (or 'q' to quit): ")
        if text.strip().lower() == "q":
            break
        results, mode = model.recommend(text)
        print("\n" + mode)
        for n, r in enumerate(results, 1):
            print(f"{n}. {r['title']} ({r['year']})  score={r['score']}")
            print("   shared keywords:", ", ".join(r["shared_keywords"]))