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
from ui import CSS, banner_html, hero_html, ticket_html

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

VERSION_LABELS = {
    "basic": "Basic (overview only)",
    "improved": "Improved (+ tagline, genres, keywords)",
    "advanced": "Advanced (+ word pairs, stemming, LSA, quality, diversity)",
}

EXAMPLES = ["Avatar", "The Dark Knight Rises", "Toy Story",
            "a detective investigates a murder in a small town",
            "funny family movie with talking animals", "spaceship battle"]


@st.cache_data(show_spinner="Loading dataset...")
def get_data(path):
    return load_raw(path)


@st.cache_resource(show_spinner="Building the model (first time only for each version)...")
def get_model(path, version):
    return MovieRecommender(df=get_data(path), config=version)


def show_table(df):
    """st.dataframe: 'width' in new Streamlit, 'use_container_width' in old ones."""
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def show_image(path):
    try:
        st.image(path, width="stretch")
    except Exception:
        st.image(path, use_container_width=True)


def show_results(results, mode_text):
    st.markdown(banner_html(mode_text), unsafe_allow_html=True)
    if not results:
        st.warning("No movies found. Try other words, or remove the genre and year filters.")
    for n, r in enumerate(results, 1):
        st.markdown(ticket_html(n, r), unsafe_allow_html=True)


def set_example(text):
    """Callback: put the chosen example into the text box."""
    st.session_state["rec_input"] = text


# ---------------- Sidebar ----------------
st.sidebar.header("Options")
try:
    default_path = default_data_path()
except FileNotFoundError:
    default_path = ""
data_path = st.sidebar.text_input("Dataset file", value=default_path)
if not data_path or not os.path.exists(data_path):
    st.error(f"Dataset file not found: `{data_path or '(empty path)'}`. "
             "See the README (section Datasets).")
    st.stop()

summary = dataset_summary(get_data(data_path))
year_lo, year_hi = summary["years"]
st.sidebar.caption(f"{summary['movies']:,} movies | {summary['distinct_genres']} genres | "
                   f"{year_lo}-{year_hi}")

version = st.sidebar.selectbox("Version", list(VERSIONS), index=2,
                               format_func=lambda v: VERSION_LABELS[v])
mode = st.sidebar.radio("Input type", ["auto", "title", "text"], horizontal=True,
                        help="auto = detect whether the input is a title or a description")
top_k = st.sidebar.slider("Number of recommendations", 3, 10, 3)

model = get_model(data_path, version)
genre = st.sidebar.selectbox("Filter by genre", ["Any"] + model.all_genres())
min_year = st.sidebar.slider("Released after year", year_lo, year_hi, year_lo)
genre_arg = None if genre == "Any" else genre
year_arg = None if min_year == year_lo else min_year

# ---------------- Main ----------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(hero_html(summary), unsafe_allow_html=True)
tab_rec, tab_cmp, tab_eval, tab_about = st.tabs(
    ["Recommend", "Compare versions", "Evaluation", "About / limits"])

with tab_rec:
    st.session_state.setdefault("rec_input", "")
    st.caption("Try one of these, or type your own:")
    ex_cols = st.columns(3)
    for n, ex in enumerate(EXAMPLES):
        label = ex if len(ex) <= 30 else ex[:28] + "…"
        ex_cols[n % 3].button(label, key=f"ex{n}", on_click=set_example, args=(ex,))
    user_input = st.text_input("Movie title or description", key="rec_input",
                               placeholder="e.g. Avatar   or   a detective investigates a murder")
    if st.button("Recommend", type="primary") and user_input.strip():
        st.session_state["rec_out"] = model.recommend(
            user_input, top_k=top_k, genre=genre_arg, min_year=year_arg, mode=mode)
    # Results are kept in session_state so they stay visible when a slider changes
    if "rec_out" in st.session_state:
        show_results(*st.session_state["rec_out"])

with tab_cmp:
    st.write("The same input is sent to the **basic** and the **advanced** version. "
             "The first run builds both models, so it can take a while.")
    cmp_input = st.text_input("Input for comparison", value="spaceship battle", key="cmp_text")
    if st.button("Compare") and cmp_input.strip():
        out = []
        for v in ["basic", "advanced"]:
            res, msg = get_model(data_path, v).recommend(
                cmp_input, top_k=top_k, genre=genre_arg, min_year=year_arg, mode=mode)
            out.append((v, res, msg))
        st.session_state["cmp_out"] = out
    if "cmp_out" in st.session_state:
        left, right = st.columns(2)
        for col, (v, res, msg) in zip((left, right), st.session_state["cmp_out"]):
            with col:
                st.markdown(f"### {VERSION_LABELS[v]}")
                show_results(res, msg)

with tab_eval:
    csv_file = os.path.join(RESULTS, "metrics.csv")
    meta_file = os.path.join(RESULTS, "metrics_meta.json")
    if not (os.path.exists(csv_file) and os.path.exists(meta_file)):
        st.warning("Run `python evaluate.py` first to create results/metrics.csv "
                   "and results/metrics_meta.json")
    else:
        metrics_df = pd.read_csv(csv_file)
        with open(meta_file, encoding="utf-8") as f:
            meta = json.load(f)
        st.write(f"Dataset: **{meta['dataset']}** ({meta['movies']:,} movies), "
                 f"**{meta['queries']}** random query movies. "
                 f"A recommendation is relevant if {meta['relevance']}.")
        st.caption("Rows marked (leak) use genres as text, so they see the answer. "
                   "Compare the A0-A6 rows for a fair test.")
        cols = ["version", "P@3", "R@10", "F1@3", "Hit@3", "MRR", "nDCG@10", "Accuracy",
                "Precision_micro", "Recall_micro", "F1_micro", "F1_macro", "Coverage"]
        cols = [c for c in cols if c in metrics_df.columns]
        show_table(metrics_df[cols].round(3))
        for img in ["ablation.png", "classification.png"]:
            p = os.path.join(RESULTS, img)
            if os.path.exists(p):
                show_image(p)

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