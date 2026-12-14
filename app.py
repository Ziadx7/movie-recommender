"""
app.py - Streamlit interface for the Movie Recommender
Run with:   streamlit run app.py
"""
import json
import os

import pandas as pd
import streamlit as st

from data_loader import dataset_summary, default_data_path, load_raw
from recommender import VERSIONS, MovieRecommender

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

VERSION_LABELS = {
    "basic": "Basic (overview only)",
    "improved": "Improved (+ tagline, genres, keywords)",
    "advanced": "Advanced (+ word pairs, stemming, LSA, quality, diversity)",
}


@st.cache_data(show_spinner="Loading dataset...")
def get_data(path):
    return load_raw(path)


@st.cache_resource(show_spinner="Building the model (first time only)...")
def get_model(path, version):
    return MovieRecommender(df=get_data(path), config=version)


def show_results(results, mode_text):
    st.info(mode_text)
    if not results:
        st.warning("No movies found. Try other words or relax the filters.")
    for n, r in enumerate(results, 1):
        with st.container(border=True):
            st.subheader(f"{n}. {r['title']} ({r['year']})")
            st.write(f"**Genres:** {', '.join(r['genres'])}   |   **Rating:** {r['vote_average']:.1f}")
            st.progress(min(r["score"], 1.0), text=f"Similarity score: {r['score']}")
            st.write("**Shared keywords:** " + (", ".join(r["shared_keywords"]) or "-"))
            st.caption(r["overview"])


# ---------------- Sidebar ----------------
st.sidebar.header("Options")
data_path = st.sidebar.text_input("Dataset file", value=default_data_path())
if not os.path.exists(data_path):
    st.error("Dataset file not found. See the README (section Datasets).")
    st.stop()

version = st.sidebar.selectbox("Version", list(VERSIONS), index=2,
                               format_func=lambda v: VERSION_LABELS[v])
mode = st.sidebar.radio("Input type", ["auto", "title", "text"], horizontal=True,
                        help="auto = detect whether the input is a title or a description")
top_k = st.sidebar.slider("Number of recommendations", 3, 10, 3)

model = get_model(data_path, version)
genre = st.sidebar.selectbox("Filter by genre", ["Any"] + model.all_genres())
min_year = st.sidebar.slider("Released after year", 1920, 2017, 1920)
genre_arg = None if genre == "Any" else genre
year_arg = None if min_year == 1920 else min_year

summary = dataset_summary(get_data(data_path))
st.sidebar.caption(f"{summary['movies']:,} movies | {summary['distinct_genres']} genres | "
                   f"{summary['years'][0]}-{summary['years'][1]}")

# ---------------- Main ----------------
st.title("🎬 Content-Based Movie Recommender")
tab_rec, tab_cmp, tab_eval, tab_about = st.tabs(
    ["Recommend", "Compare versions", "Evaluation", "About / limits"])

EXAMPLES = ["Avatar", "The Dark Knight Rises", "Toy Story",
            "a detective investigates a murder in a small town",
            "funny family movie with talking animals", "spaceship battle"]

with tab_rec:
    st.write("Type a **movie title** or **describe what you like**.")
    choice = st.selectbox("Examples (optional)", [""] + EXAMPLES)
    user_input = st.text_input("Movie title or description", value=choice,
                               placeholder="e.g. Avatar   or   a detective investigates a murder")
    if st.button("Recommend", type="primary") and user_input.strip():
        results, msg = model.recommend(user_input, top_k=top_k, genre=genre_arg,
                                       min_year=year_arg, mode=mode)
        show_results(results, msg)

with tab_cmp:
    st.write("The same input is sent to the **basic** and the **advanced** version.")
    cmp_input = st.text_input("Input for comparison", value="spaceship battle", key="cmp")
    if st.button("Compare") and cmp_input.strip():
        left, right = st.columns(2)
        for col, v in [(left, "basic"), (right, "advanced")]:
            with col:
                st.markdown(f"### {VERSION_LABELS[v]}")
                res, msg = get_model(data_path, v).recommend(
                    cmp_input, top_k=top_k, genre=genre_arg, min_year=year_arg, mode=mode)
                show_results(res, msg)

with tab_eval:
    csv_file = os.path.join(RESULTS, "metrics.csv")
    if not os.path.exists(csv_file):
        st.warning("Run `python evaluate.py` first to create results/metrics.csv")
    else:
        res = pd.read_csv(csv_file)
        meta = json.load(open(os.path.join(RESULTS, "metrics_meta.json")))
        st.write(f"Dataset: **{meta['dataset']}** ({meta['movies']:,} movies), "
                 f"**{meta['queries']}** random query movies. "
                 f"A recommendation is relevant if {meta['relevance']}.")
        st.caption("Rows marked (leak) use genres as text, so they see the answer. "
                   "Compare the A0-A6 rows for a fair test.")
        cols = ["version", "P@3", "R@10", "F1@3", "Hit@3", "MRR", "nDCG@10", "Accuracy",
                "Precision_micro", "Recall_micro", "F1_micro", "F1_macro", "Coverage"]
        st.dataframe(res[cols].round(3), hide_index=True, use_container_width=True)
        for img in ["ablation.png", "classification.png"]:
            p = os.path.join(RESULTS, img)
            if os.path.exists(p):
                st.image(p)

with tab_about:
    st.markdown("""
**How it works.** Text of every movie -> TF-IDF vectors -> cosine similarity -> top-k.

**Known weaknesses and what was done**
| Weakness | Fix in the advanced version |
|---|---|
| Matches words, not meaning (spaceship != starship) | LSA vectors added to the similarity |
| Plural / word forms differ (toy, toys) | Stemming |
| Single words lose context | Word pairs ("space war") |
| Ignores quality | Re-ranking with the weighted rating |
| Sequels take all places | Diversity (MMR) |
| Title read as text and the opposite | Input type switch (auto / title / text) |

**Still open:** English only, no user history, no cast/director, short overviews.
""")
