# Content-Based Movie Recommender

Give a **movie title** or a **description** ("funny family movie with talking animals") and get
the most similar movies with similarity scores and shared keywords.
TF-IDF + cosine similarity, extended with stemming, word pairs, LSA, quality re-ranking and diversity.
Streamlit interface, full evaluation (Precision / Recall / F1 / Accuracy / nDCG), unit tests.

## Project layout
| Path | Purpose |
|---|---|
| `recommender.py` | model: cleaning, TF-IDF, LSA, ranking, shared keywords (3 versions + ablation steps) |
| `data_loader.py` | loads TMDB 5000 **and** the 45k "The Movies Dataset" automatically |
| `evaluate.py` | metrics, baselines, ablation, charts -> `results/` |
| `benchmark_scale.py` | speed test for a ~45k catalogue |
| `app.py` | Streamlit interface (4 tabs: Recommend, Compare, Evaluation, About) |
| `tests/` | 17 unit tests |
| `docs/DOCUMENTATION.md` | full documentation (method, results, weaknesses and fixes) |

## Install and run
    pip install -r requirements.txt
    streamlit run app.py                 # web interface
    python recommender.py advanced       # terminal version (basic | improved | advanced)
    python evaluate.py                   # metrics -> results/metrics.csv + charts
    python -m unittest discover -s tests -v

## Datasets
* **Included:** `data/tmdb_5000_movies.csv` (4,803 movies).
* **Large real dataset (recommended for the exam, ~45,000 movies):**
  download "The Movies Dataset" from Kaggle
  (https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) and put
  `movies_metadata.csv` and `keywords.csv` inside `data/`.
  The program picks it up automatically (or set `MOVIE_DATA=path/to/file.csv`). Then:

        python evaluate.py --data data/movies_metadata.csv --n 2000
        python benchmark_scale.py --data data/movies_metadata.csv

## Versions
| Version | Text used | Extras |
|---|---|---|
| basic | overview | - |
| improved | + tagline, genres, keywords | - |
| advanced | same as improved | word pairs, stemming, LSA, quality re-ranking, diversity |

## Main results (1,000 random movies, TMDB 5000, genres hidden from the model)
| Version | P@3 | nDCG@10 | F1 (genre prediction) |
|---|---|---|---|
| Random baseline | 0.125 | 0.177 | 0.156 |
| Basic (overview only) | 0.291 | 0.301 | 0.535 |
| Best fair version (A4: + LSA) | 0.400 | 0.380 | 0.610 |

Details, all metrics and the honest discussion: `docs/DOCUMENTATION.md`.

## Team
Member 1 - data loading and cleaning | Member 2 - model and evaluation | Member 3 - interface, tests, slides
(replace with real names)
