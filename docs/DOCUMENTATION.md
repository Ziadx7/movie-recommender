# Documentation - Content-Based Movie Recommender

## 1. Goal
Input: a movie title or a free description. Output: top-k similar movies, similarity scores
and the shared keywords. Content-based: only movie text is used, no user history.

## 2. Architecture
    CSV -> data_loader.load_raw -> standard table
        -> recommender.build_text (fields chosen by the version)
        -> TF-IDF (+ optional LSA) -> similarity -> [quality re-rank] -> [MMR diversity] -> top-k
    app.py (Streamlit)  /  evaluate.py (metrics)  /  tests/

Standard table columns: id, title, overview, tagline, genres_list, keywords_list, year,
popularity, vote_average, vote_count.

## 3. Method
1. **Text**: overview (+ tagline, genres written twice, keywords), lowercase, letters only.
2. **TF-IDF**: rare words get a high weight. English stop words removed.
3. **Cosine similarity** between the query vector and every movie.
4. **Title or text**: if the input matches a title (exact or `difflib` close match, cutoff 0.75) the
   movie's own vector is the query and the movie is excluded. The interface has a switch
   (auto / title / text) to override the detection.
5. **Shared keywords**: words present in both vectors, ranked by the product of their weights;
   a single word already inside a shown pair is hidden.

## 4. Weaknesses and the improvement for each
| # | Weakness (from the first report) | Improvement | Measured effect (P@3, no genre leakage) |
|---|---|---|---|
| 1 | Only overview is used, short text | tagline + keywords | 0.291 -> 0.342 |
| 2 | Single words lose context, one-time words add noise | word pairs, sublinear tf, min_df=2 | 0.342 -> 0.350 |
| 3 | toy / toys are different words | stemming (own small stemmer) | 0.350 -> 0.355 |
| 4 | Words not meaning (spaceship != starship) | LSA vector (TruncatedSVD, 150 dims) mixed 40% into the similarity | 0.355 -> 0.400 |
| 5 | Ratings and popularity ignored | re-rank 30 candidates by weighted rating percentile | 0.400 -> 0.391 (precision slightly down, better-rated movies shown) |
| 6 | Sequels take all places | MMR diversity (lambda 0.85) | 0.391 -> 0.388 (slightly down, less repetition) |
| 7 | A title-like text read as a title | manual input-type switch | not measured (interface feature) |

Steps 5 and 6 are **trade-offs**, not accuracy gains: they cost about 1 point of precision.
They are reported as such. Still open: English only, no cast/director, no user history.

## 5. Evaluation
### 5.1 Protocol
* Data: TMDB 5000, 4,771 movies that have genres. 1,000 random query movies (seed 42).
* No human labels exist, so **relevance = genre Jaccard >= 0.5** between the query movie and the
  recommended movie.
* Genres are **not** in the text of versions A0-A6, so the model cannot see the answer.
  The rows `improved (leak)` and `advanced (leak)` use genres as text; their high numbers are
  not a fair measure and are shown only for reference.
* Baselines: random movies, and the most-voted movies.
* 95% confidence intervals are in `results/metrics.csv` (columns `*_ci`).

### 5.2 Metrics
* Ranking: Precision@k, Recall@k, F1@k, HitRate@k, MRR, nDCG@k (graded by Jaccard), Coverage.
* Classification: each movie's genres are predicted from its 10 nearest movies (weighted vote,
  a genre is predicted if it has >= 35% of the votes). Accuracy (exact genre set), Hamming accuracy,
  micro and macro Precision / Recall / F1.
* Recall@k is small by definition: thousands of movies are relevant and only k are shown
  (R@10 = 0.006-0.008). Use it to compare versions, not as an absolute value.

### 5.3 Results (TMDB 5000, 1,000 queries)
| Version | P@3 | R@10 | Hit@3 | MRR | nDCG@10 | Accuracy | Prec (micro) | Rec (micro) | F1 (micro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.125 | 0.002 | 0.316 | 0.259 | 0.177 | 0.041 | 0.279 | 0.108 | 0.156 | 0.071 |
| Most popular | 0.099 | 0.002 | 0.254 | 0.193 | 0.162 | 0.003 | 0.244 | 0.094 | 0.136 | 0.020 |
| A0 overview (basic) | 0.291 | 0.006 | 0.567 | 0.485 | 0.301 | 0.116 | 0.546 | 0.524 | 0.535 | 0.382 |
| A1 + tagline + keywords | 0.342 | 0.008 | 0.639 | 0.532 | 0.352 | 0.139 | 0.583 | 0.610 | 0.596 | 0.473 |
| A2 + pairs, sublinear, min_df | 0.350 | 0.008 | 0.654 | 0.558 | 0.360 | 0.136 | 0.602 | 0.623 | 0.612 | 0.497 |
| A3 + stemming | 0.355 | 0.008 | 0.659 | 0.561 | 0.361 | 0.135 | 0.596 | 0.624 | 0.610 | 0.491 |
| A4 + LSA | 0.400 | 0.008 | 0.701 | 0.588 | 0.380 | 0.136 | 0.591 | 0.629 | 0.610 | 0.500 |
| A5 + quality | 0.391 | 0.008 | 0.679 | 0.579 | 0.378 | 0.144 | 0.593 | 0.610 | 0.602 | 0.493 |
| A6 + diversity | 0.388 | 0.008 | 0.692 | 0.581 | 0.376 | 0.145 | 0.599 | 0.612 | 0.606 | 0.490 |
| improved (leak) | 0.531 | 0.014 | 0.820 | 0.697 | 0.493 | 0.266 | 0.703 | 0.839 | 0.765 | 0.765 |
| advanced (leak) | 0.869 | 0.025 | 0.973 | 0.932 | 0.784 | 0.704 | 0.901 | 0.942 | 0.921 | 0.883 |

Charts: `results/ablation.png`, `results/classification.png`.

### 5.4 Reading the results
* Every content-based version is far above both baselines (P@3 0.29-0.40 vs 0.10-0.13).
* Richer text gives the biggest gain (+5 points P@3). LSA gives the second (+4.5 points).
* Exact-set Accuracy stays low (0.12-0.15) because predicting the complete genre set of a movie is
  hard; the micro F1 of 0.53-0.61 and Hamming accuracy of about 0.90 show that most single genres are right.
* The genre-based ground truth is a proxy: two movies can be good recommendations without sharing
  genres. A user study would be the next step.

## 6. Scalability
`python benchmark_scale.py` on a 43k-row catalogue (the 4.8k movies repeated 9 times - speed test
only): basic build 1.5 s, query 7 ms; advanced build 17 s, query 41 ms.
Memory is kept low with sparse matrices and float32.
**Quality on the real 45k dataset has not been measured here** (no internet access when this was
prepared). Run `python evaluate.py --data data/movies_metadata.csv` once the file is downloaded
and paste the new table in section 5.3.

## 7. Interface
Tabs: Recommend (title or text, examples, input-type switch, genre / year filters, 3-10 results),
Compare versions (basic vs advanced side by side), Evaluation (table + charts from `results/`),
About (weaknesses and fixes). Cards show genres, rating, similarity bar, shared keywords, overview.

## 8. Testing
`python -m unittest discover -s tests -v` -> 17 tests: cleaning, stemming, loader (both formats,
corrupted rows), title / typo / text modes, filters, empty and nonsense input, sorted scores,
metric functions. A GitHub Actions workflow runs them on every push.

## 9. Limitations
English only; no user history (no personalisation); no cast, director or poster;
ground truth based on genres; LSA is a light semantic model - sentence embeddings would be stronger.

## 10. Future work
sentence-transformers embeddings; cast and director (credits.csv); user study; collaborative signal
(MovieLens ratings) for a hybrid recommender.
