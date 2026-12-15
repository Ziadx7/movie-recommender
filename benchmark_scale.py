"""
benchmark_scale.py - checks that the system stays fast on a catalogue of ~45,000 movies.

Real catalogue :  python benchmark_scale.py --data data/movies_metadata.csv
Synthetic test :  python benchmark_scale.py --synthetic            (repeats the small dataset)

--synthetic copies the 4.8k movies --repeat times. It is ONLY a rough speed/memory test:
the vocabulary stays small and every movie has identical copies, so the numbers are
optimistic (quality numbers must come from the real file, see README).
"""
import argparse
import json
import statistics
import time

import pandas as pd

from data_loader import default_data_path, load_raw
from recommender import MovieRecommender

TITLE_QUERIES = ["Toy Story"]
TEXT_QUERIES = ["spaceship battle", "a detective investigates a murder in a small town"]
ROUNDS = 5


def rss_mb():
    """Resident memory of this process in MB (None if psutil is not installed)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return None


def time_queries(model, queries):
    """Run each query ROUNDS times (after a warm-up) and return times in ms."""
    model.recommend(queries[0])          # warm-up: lazy init, caches, BLAS threads
    times = []
    for q in queries * ROUNDS:
        t = time.perf_counter()
        model.recommend(q)
        times.append((time.perf_counter() - t) * 1000)
    return times


def p95(values):
    values = sorted(values)
    return values[max(int(len(values) * 0.95) - 1, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", action="store_true",
                    help="repeat the dataset --repeat times (speed test only)")
    ap.add_argument("--repeat", type=int, default=9, help="copies used with --synthetic")
    ap.add_argument("--out", default=None, help="optional JSON file to save the numbers")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")

    df = load_raw(args.data or default_data_path())
    if args.synthetic:
        df = pd.concat([df] * args.repeat, ignore_index=True)
        print(f"Synthetic catalogue: {len(df)} rows (copies) - speed test only")
    else:
        print(f"Catalogue: {len(df)} movies")
        if len(df) < 10_000:
            print("  (small catalogue; use --synthetic or --data movies_metadata.csv to test ~45k)")

    if rss_mb() is None:
        print("  (install psutil to also measure memory: pip install psutil)")

    report = []
    for name in ["basic", "advanced"]:
        mem0 = rss_mb()
        t = time.perf_counter()
        model = MovieRecommender(df=df, config=name)
        build = time.perf_counter() - t
        mem1 = rss_mb()
        mem_delta = (mem1 - mem0) if (mem0 is not None and mem1 is not None) else None

        title_ms = time_queries(model, TITLE_QUERIES)
        text_ms = time_queries(model, TEXT_QUERIES)
        row = {
            "version": name, "movies": len(df), "build_s": round(build, 2),
            "vocabulary": len(model.words), "memory_mb": None if mem_delta is None else round(mem_delta),
            "title_median_ms": round(statistics.median(title_ms)),
            "text_median_ms": round(statistics.median(text_ms)),
            "text_p95_ms": round(p95(text_ms)),
        }
        report.append(row)
        mem_txt = "n/a" if mem_delta is None else f"{mem_delta:6.0f} MB"
        print(f"{name:<9} build {build:5.1f} s | vocab {len(model.words):>7} | memory +{mem_txt} | "
              f"title {row['title_median_ms']:5d} ms | text median {row['text_median_ms']:5d} ms "
              f"(p95 {row['text_p95_ms']} ms)")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()