"""
data_loader.py
Loading and cleaning movie datasets.

Two real datasets are supported (format is detected automatically):

1. TMDB 5000 Movies          -> tmdb_5000_movies.csv           (4,803 movies)
2. The Movies Dataset (TMDB) -> movies_metadata.csv (+ keywords.csv)  (~45,000 movies)
   https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset

Both are converted to ONE standard table with these columns:
    id, title, overview, tagline, genres_list, keywords_list,
    year, popularity, vote_average, vote_count
"""

import ast
import json
import os
import re

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def default_data_path():
    """First existing file from the candidate list (read at call time)."""
    candidates = [
        os.environ.get("MOVIE_DATA", ""),
        os.path.join(DATA_DIR, "movies_metadata.csv"),      # large dataset (if downloaded)
        os.path.join(DATA_DIR, "tmdb_5000_movies.csv"),     # small dataset (included)
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        "No dataset found. Put tmdb_5000_movies.csv or movies_metadata.csv in the data/ "
        "folder, or set the MOVIE_DATA environment variable.")


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def names_from_json(text):
    """The CSV stores lists like '[{"id": 28, "name": "Action"}]'.
    Returns ['Action'].  Bad / missing values give [].
    json.loads is much faster; movies_metadata.csv uses Python-style quotes,
    so ast.literal_eval is kept as a fallback."""
    if not isinstance(text, str) or not text:
        return []
    try:
        items = json.loads(text)
    except ValueError:
        try:
            items = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return []
    try:
        return [item["name"] for item in items]
    except (TypeError, KeyError):
        return []


# Anything that is not a letter (digits and underscore included) becomes a space.
# Unicode letters are kept, same behaviour as the old isalpha() loop, but much faster.
_NON_LETTER = re.compile(r"[\W\d_]+")


def clean_text(text):
    """Lowercase + keep only letters and spaces.
    (Stop words are removed later, in the vectorizer.)"""
    return _NON_LETTER.sub(" ", str(text).lower()).strip()


STANDARD_COLUMNS = ["id", "title", "overview", "tagline", "genres_list",
                    "keywords_list", "year", "popularity", "vote_average", "vote_count"]
REQUIRED_COLUMNS = ["title", "overview", "genres", "release_date"]


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------
def load_raw(csv_path, keywords_path=None):
    """Read a dataset file and return the standard table (no text column yet)."""
    df = pd.read_csv(csv_path, low_memory=False)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(csv_path)} is missing required columns: {missing}")

    is_large_format = "belongs_to_collection" in df.columns or "imdb_id" in df.columns
    if is_large_format:
        # In movies_metadata.csv, 'id' is text and a few rows are corrupted.
        df["id"] = pd.to_numeric(df["id"], errors="coerce")
        df = df.dropna(subset=["id"]).copy()
        df["id"] = df["id"].astype(int)
        df = df.drop_duplicates(subset="id")

        # Keywords live in a separate file: keywords.csv (id, keywords)
        if keywords_path is None:
            guess = os.path.join(os.path.dirname(csv_path), "keywords.csv")
            keywords_path = guess if os.path.exists(guess) else None
        if keywords_path:
            kw = pd.read_csv(keywords_path)
            kw["id"] = pd.to_numeric(kw["id"], errors="coerce")
            kw = kw.dropna(subset=["id"]).drop_duplicates(subset="id")
            kw["id"] = kw["id"].astype(int)
            df = df.drop(columns=[c for c in ["keywords"] if c in df.columns])
            df = df.merge(kw[["id", "keywords"]], on="id", how="left")
        elif "keywords" not in df.columns:
            df["keywords"] = "[]"

    if "keywords" not in df.columns:
        df["keywords"] = "[]"
    if "tagline" not in df.columns:
        df["tagline"] = ""

    df["overview"] = df["overview"].fillna("").astype(str)
    df["tagline"] = df["tagline"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)

    # Filter first, so the slow per-row parsing below runs on fewer rows
    df = df[(df["overview"].str.strip() != "") & (df["title"].str.strip() != "")].copy()

    df["genres_list"] = df["genres"].apply(names_from_json)
    df["keywords_list"] = df["keywords"].apply(names_from_json)
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    for col in ["popularity", "vote_average", "vote_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if "id" not in df.columns:
        df["id"] = range(len(df))

    # Same title + same year = duplicate record (keep the one with most votes)
    df = (df.sort_values("vote_count", ascending=False)
            .drop_duplicates(subset=["title", "year"])
            .sort_index())

    df = df.reset_index(drop=True)
    return df[STANDARD_COLUMNS].copy()


def dataset_summary(df):
    """Numbers used in the documentation / interface."""
    years = df["year"].dropna()
    year_range = (int(years.min()), int(years.max())) if len(years) else (0, 0)
    return {
        "movies": int(len(df)),
        "with_genres": int((df["genres_list"].str.len() > 0).sum()),
        "with_keywords": int((df["keywords_list"].str.len() > 0).sum()),
        "years": year_range,
        "distinct_genres": len({g for lst in df["genres_list"] for g in lst}),
    }