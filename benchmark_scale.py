"""
benchmark_scale.py - checks that the system stays fast on a catalogue of ~45,000 movies.

Without the real 45k dataset this script repeats the 4.8k movies 9 times.  That is ONLY a
speed/memory test (quality numbers must come from the real file, see README).
With the real file:  python benchmark_scale.py --data data/movies_metadata.csv
"""
import argparse
import time

import pandas as pd

from data_loader import default_data_path, load_raw
from recommender import VERSIONS, MovieRecommender

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--repeat", type=int, default=9, help="copies of a small dataset (synthetic)")
args = ap.parse_args()

df = load_raw(args.data or default_data_path())
if len(df) < 10_000:
    df = pd.concat([df] * args.repeat, ignore_index=True)
    print(f"Synthetic catalogue: {len(df)} rows (copies) - speed test only")
else:
    print(f"Real catalogue: {len(df)} movies")

for name in ["basic", "advanced"]:
    t = time.time()
    m = MovieRecommender(df=df, config=name)
    build = time.time() - t
    qs = ["Toy Story", "spaceship battle", "a detective investigates a murder in a small town"]
    t = time.time()
    for q in qs * 5:
        m.recommend(q)
    per_query = (time.time() - t) / (len(qs) * 5) * 1000
    print(f"{name:<9} build {build:5.1f} s | vocabulary {len(m.words):>7} | query {per_query:6.0f} ms")
