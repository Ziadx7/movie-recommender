"""
evaluate.py - measures the recommender with standard metrics.

Ground truth (no human labels exist, so genres are used):
    a recommended movie is RELEVANT to the query movie if the Jaccard overlap of their
    genre sets is >= 0.5.
    (P@k, R@k, F1@k, Hit@k and MRR use this binary relevance. nDCG@k uses the Jaccard
    value itself as a graded gain.)
IMPORTANT: for the ablation table the genres are NOT part of the text (versions A0..A6),
so the model never sees the answer.  The versions "improved" and "advanced" DO use genres
as text; they are shown only for reference and marked (leak).
NOTE: because relevance is defined by genres, features that are not about genres
(quality re-ranking, diversity/MMR) are not rewarded by these metrics.

Two kinds of metrics
  1) Ranking  : Precision@k, Recall@k, F1@k, HitRate@k, MRR, nDCG@k, Coverage (top-k)
  2) Classification (kNN genre prediction from the top-10 neighbours):
       Accuracy (exact genre set), Hamming accuracy, micro/macro Precision, Recall, F1

Run:  python evaluate.py                       # 1000 random movies, default dataset
      python evaluate.py --data data/movies_metadata.csv --n 2000
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from data_loader import default_data_path, load_raw
from recommender import ABLATION, VERSIONS, MovieRecommender

REL_THRESHOLD = 0.5      # genre Jaccard needed to call a recommendation "relevant"
VOTE_THRESHOLD = 0.35    # share of neighbour votes needed to predict a genre


class GroundTruth:
    """Genre matrix + fast Jaccard of one movie against all movies."""
    def __init__(self, df):
        self.mlb = MultiLabelBinarizer()
        self.G = self.mlb.fit_transform(df["genres_list"]).astype(np.float32)
        self.size = self.G.sum(axis=1)

    def jaccard_all(self, i):
        inter = self.G @ self.G[i]
        union = self.size + self.size[i] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, inter / union, 0.0)


def dcg(gains):
    return sum(g / np.log2(r + 2) for r, g in enumerate(gains))


def per_query_metrics(rec_rows, jac, i, ks):
    """jac = Jaccard of query i vs all movies. rec_rows = recommended rows (best first)."""
    relevant = jac >= REL_THRESHOLD
    relevant[i] = False
    n_rel = int(relevant.sum())

    # ideal ranking for nDCG, computed once per query (the query movie itself is excluded)
    jac_no_self = jac.copy()
    jac_no_self[i] = 0
    ideal_all = np.sort(jac_no_self)[::-1]

    out = {}
    for k in ks:
        top = rec_rows[:k]
        hits = int(sum(relevant[row_id] for row_id in top))
        precision = hits / k
        recall = hits / n_rel if n_rel else 0.0
        out[f"P@{k}"] = precision
        out[f"R@{k}"] = recall
        out[f"F1@{k}"] = (2 * precision * recall / (precision + recall)
                          if (precision + recall) else 0.0)
        out[f"Hit@{k}"] = float(hits > 0)
        ideal_dcg = dcg(ideal_all[:k])
        out[f"nDCG@{k}"] = dcg([jac[row_id] for row_id in top]) / ideal_dcg if ideal_dcg > 0 else 0.0
    rr = 0.0
    for rank, row_id in enumerate(rec_rows[:max(ks)], 1):
        if relevant[row_id]:
            rr = 1 / rank
            break
    out["MRR"] = rr
    return out


def predict_genres(rows, sims, df_genres, vote_threshold=VOTE_THRESHOLD):
    """Weighted vote of the neighbours' genres.
    Negative scores are clipped to 0. If all scores are 0 (e.g. the baselines),
    every neighbour gets an equal vote."""
    w = np.maximum(np.asarray(sims, dtype=float), 0.0)
    if len(w) and w.sum() == 0:
        w = np.ones(len(w))
    total = w.sum() or 1.0
    votes = {}
    for r, s in zip(rows, w):
        for g in df_genres[r]:
            votes[g] = votes.get(g, 0.0) + s
    pred = {g for g, v in votes.items() if v / total >= vote_threshold}
    if not pred and votes:                       # always predict at least one genre
        pred = {max(votes, key=votes.get)}
    return pred


def classification_metrics(true_sets, pred_sets):
    mlb = MultiLabelBinarizer()
    mlb.fit([s for s in true_sets] + [s for s in pred_sets])
    Y, P = mlb.transform(true_sets), mlb.transform(pred_sets)
    tp, fp, fn = (Y & P).sum(0), ((1 - Y) & P).sum(0), (Y & (1 - P)).sum(0)

    def f1(p, r):
        return 2 * p * r / (p + r) if (p + r) else 0.0

    micro_p = tp.sum() / max(tp.sum() + fp.sum(), 1)
    micro_r = tp.sum() / max(tp.sum() + fn.sum(), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_c = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r_c = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1_c = np.where(p_c + r_c > 0, 2 * p_c * r_c / (p_c + r_c), 0.0)
    return {
        "Accuracy": float((Y == P).all(axis=1).mean()),      # exact genre set
        "HammingAcc": float((Y == P).mean()),
        "Precision_micro": micro_p, "Recall_micro": micro_r, "F1_micro": f1(micro_p, micro_r),
        "Precision_macro": float(p_c.mean()), "Recall_macro": float(r_c.mean()),
        "F1_macro": float(f1_c.mean()),                      # mean of the per-genre F1
    }


def evaluate_model(name, rec_fn, truth, df, query_rows, ks, k_class=10):
    """rec_fn(row, k) -> [(row, score), ...]"""
    metrics, true_sets, pred_sets, recommended = [], [], [], set()
    t_rec = 0.0                                   # time spent in the recommender only
    for i in query_rows:
        jac = truth.jaccard_all(i)
        t = time.perf_counter()
        found = rec_fn(i, max(max(ks), k_class))
        t_rec += time.perf_counter() - t
        rows = [r for r, _ in found]
        metrics.append(per_query_metrics(rows, jac, i, ks))
        recommended.update(rows[:max(ks)])
        nb = found[:k_class]
        pred_sets.append(predict_genres([r for r, _ in nb], [s for _, s in nb], df["genres_list"]))
        true_sets.append(set(df.loc[i, "genres_list"]))
    ms = t_rec / len(query_rows) * 1000

    table = pd.DataFrame(metrics)
    row = {"version": name}
    for col in table.columns:
        row[col] = table[col].mean()
        row[col + "_ci"] = 1.96 * table[col].std() / np.sqrt(len(table))
    row["Coverage"] = len(recommended) / len(df)          # distinct movies in the top-10 lists
    row.update(classification_metrics(true_sets, pred_sets))
    row["ms_per_query"] = ms
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=1000, help="number of random query movies")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    ks = [3, 10]
    os.makedirs(args.out, exist_ok=True)

    path = args.data or default_data_path()
    df = load_raw(path)
    df = df[df["genres_list"].str.len() > 0].reset_index(drop=True)
    print(f"Dataset: {os.path.basename(path)}  movies with genres: {len(df)}")

    truth = GroundTruth(df)
    rng = np.random.RandomState(args.seed)
    query_rows = rng.choice(len(df), size=min(args.n, len(df)), replace=False)
    print(f"Query movies: {len(query_rows)} (seed {args.seed})")

    rows = []

    # ----- baselines -----
    rand_rng = np.random.RandomState(args.seed + 1)

    def random_fn(i, k):
        picks = [r for r in rand_rng.choice(len(df), k + 1, replace=False) if r != i][:k]
        return [(int(r), 0.0) for r in picks]
    rows.append(evaluate_model("Baseline: random", random_fn, truth, df, query_rows, ks))

    popular = df["vote_count"].sort_values(ascending=False).index.tolist()

    def popular_fn(i, k):
        return [(int(r), 0.0) for r in [r for r in popular[:k + 1] if r != i][:k]]
    rows.append(evaluate_model("Baseline: most popular", popular_fn, truth, df, query_rows, ks))

    # classification baseline: always predict the most frequent genre
    genre_counts = pd.Series([g for lst in df["genres_list"] for g in lst]).value_counts()
    top_genre = genre_counts.index[0]
    true_sets = [set(df.loc[i, "genres_list"]) for i in query_rows]
    majority = {"version": f"Baseline: always '{top_genre}'"}
    majority.update(classification_metrics(true_sets, [{top_genre}] * len(true_sets)))
    rows.append(majority)       # ranking columns stay empty (NaN) for this row

    # ----- ablation (no genre leakage) and reference versions -----
    configs = [(c, "") for c in ABLATION] + [(VERSIONS["improved"], " (leak)"),
                                              (VERSIONS["advanced"], " (leak)")]
    for cfg, tag in configs:
        t0 = time.perf_counter()
        model = MovieRecommender(df=df, config=cfg)
        build = time.perf_counter() - t0

        # row numbers from the model must match the rows of df used by the ground truth
        model_df = getattr(model, "df", None)
        if model_df is not None and len(model_df) != len(df):
            raise RuntimeError("MovieRecommender changed the number of rows: "
                               "row indices would no longer match the ground truth.")

        def rec_fn(i, k, m=model):
            query, lang = m.query_from_row(i)
            return m.rank(query, lang, k=k, exclude=i)

        row = evaluate_model(cfg.name + tag, rec_fn, truth, df, query_rows, ks)
        row["vocabulary"] = len(model.words)
        row["build_seconds"] = build
        rows.append(row)
        print(f"{row['version']:<45} P@3={row['P@3']:.3f} nDCG@10={row['nDCG@10']:.3f} "
              f"Acc={row['Accuracy']:.3f} F1micro={row['F1_micro']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    meta = {"dataset": os.path.basename(path), "movies": len(df), "queries": int(len(query_rows)),
            "seed": args.seed, "relevance": f"genre Jaccard >= {REL_THRESHOLD}",
            "genre_vote_threshold": VOTE_THRESHOLD}
    with open(os.path.join(args.out, "metrics_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    make_charts(res, args.out)
    print(f"\nSaved to {args.out}/metrics.csv, metrics_meta.json and PNG charts")


def make_charts(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Only rows that have ranking metrics (the "always predict X" baseline does not)
    abl = res[res["version"].str.match(r"^(Baseline|A\d)") & res["P@3"].notna()]
    if len(abl):
        colors = ["#9aa5b8" if v.startswith("Baseline") else "#c2410c" for v in abl["version"]]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for a, col, title in [(ax[0], "P@3", "Precision@3"), (ax[1], "nDCG@10", "nDCG@10")]:
            a.barh(abl["version"], abl[col], xerr=abl[col + "_ci"], color=colors)
            a.set_title(title + " (genres NOT in the text)")
            a.invert_yaxis()
            a.grid(axis="x", alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, "ablation.png"), dpi=130)
        plt.close()
    else:
        print("No ablation rows found: ablation.png not created")

    sel = res[res["version"].str.startswith(("A0", "A6"))]
    if len(sel):
        cols = ["Accuracy", "Precision_micro", "Recall_micro", "F1_micro", "F1_macro"]
        fig, a = plt.subplots(figsize=(8, 4.5))
        w = 0.38
        for n, (_, r) in enumerate(sel.iterrows()):
            a.bar(np.arange(len(cols)) + n * w, [r[c] for c in cols], w, label=r["version"])
        a.set_xticks(np.arange(len(cols)) + w / 2)
        a.set_xticklabels(cols)
        a.set_title("Genre prediction from top-10 neighbours: basic vs best")
        a.legend()
        a.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, "classification.png"), dpi=130)
        plt.close()
    else:
        print("No A0/A6 rows found: classification.png not created")


if __name__ == "__main__":
    main()