"""
app.py
Streamlit UI: explore movie recommendations two ways —
1) "Because you liked X" (pure content-based similarity)
2) "For user #N" (collaborative / hybrid, personalized to a MovieLens user's rating history)
"""
import streamlit as st
import pandas as pd

from data_loader import load_ratings, load_items, load_users
from content_based import ContentRecommender
from collaborative import CollaborativeRecommender
from hybrid import HybridRecommender
from evaluate import precision_recall_at_k, coverage

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading data and training models (first run only)...")
def load_and_train():
    ratings, items, users = load_ratings(), load_items(), load_users()

    content_model = ContentRecommender(items).fit()
    collab_model = CollaborativeRecommender()
    fit_metrics = collab_model.fit(ratings)
    hybrid_model = HybridRecommender(content_model, collab_model, alpha=0.6)

    return ratings, items, users, content_model, collab_model, hybrid_model, fit_metrics


@st.cache_data(show_spinner="Computing evaluation metrics...")
def compute_eval_metrics(_collab_model, ratings, item_ids, k=10, n_users=80):
    pr = precision_recall_at_k(_collab_model, ratings, k=k, n_users=n_users)
    cov = coverage(_collab_model, ratings, item_ids, k=k, n_users=n_users)
    return pr, cov


def render_results(df: pd.DataFrame, score_col: str, score_label: str):
    if df.empty:
        st.info("No recommendations found.")
        return
    for _, row in df.iterrows():
        c1, c2, c3 = st.columns([5, 3, 2])
        c1.markdown(f"**{row['title']}**")
        c2.caption(row["genres_str"])
        c3.markdown(f"`{score_label}: {row[score_col]:.3f}`")


ratings, items, users, content_model, collab_model, hybrid_model, fit_metrics = load_and_train()

st.title("Movie Recommendation Engine")
st.caption("MovieLens-100K · content-based + collaborative filtering (SVD) + hybrid blend")

tab1, tab2, tab3 = st.tabs(["Because you liked...", "Recommend for a user", "Model metrics"])

with tab1:
    st.subheader("Content-based: \"if you liked X, you'll like...\"")
    movie_choice = st.selectbox(
        "Pick a movie you like:",
        options=items.sort_values("title")["title"],
        index=None,
        placeholder="Start typing a movie title...",
    )
    k1 = st.slider("How many recommendations?", 5, 20, 10, key="k1")
    if movie_choice:
        item_id = items.loc[items["title"] == movie_choice, "item_id"].iloc[0]
        similar = content_model.similar_items(item_id, k=k1)
        st.write(f"Because you liked **{movie_choice}**:")
        render_results(similar, "score", "similarity")

with tab2:
    st.subheader("Personalized: collaborative / hybrid for a MovieLens user")
    mode = st.radio("Recommender", ["Hybrid (recommended)", "Collaborative only"], horizontal=True)
    user_id = st.selectbox("Pick a user ID:", options=sorted(users["user_id"].unique()))
    k2 = st.slider("How many recommendations?", 5, 20, 10, key="k2")

    user_ratings = ratings[ratings.user_id == user_id].merge(items[["item_id", "title"]], on="item_id")
    rated_ids = set(user_ratings["item_id"])

    with st.expander(f"User {user_id}'s rating history ({len(user_ratings)} movies)"):
        st.dataframe(
            user_ratings[["title", "rating"]].sort_values("rating", ascending=False),
            hide_index=True, use_container_width=True,
        )

    if st.button("Get recommendations", type="primary"):
        if mode == "Hybrid (recommended)":
            recs = hybrid_model.recommend_for_user(user_id, rated_ids, items, k=k2)
            st.write(f"Top {k2} hybrid recommendations for user {user_id} "
                     f"(recommended because you liked movies similar in genre AND rated by "
                     f"similar users):")
            render_results(recs, "hybrid_score", "hybrid")
        else:
            recs = collab_model.recommend_for_user(user_id, rated_ids, items, k=k2)
            st.write(f"Top {k2} collaborative-filtering recommendations for user {user_id} "
                     f"(recommended because similar users rated these highly):")
            render_results(recs, "score", "predicted rating")

with tab3:
    st.subheader("Model performance")
    c1, c2 = st.columns(2)
    c1.metric("SVD RMSE (held-out test set)", f"{fit_metrics['rmse']:.4f}")
    c2.metric("SVD MAE (held-out test set)", f"{fit_metrics['mae']:.4f}")

    st.markdown("---")
    if st.button("Compute precision@k / recall@k / coverage (~30s)"):
        pr, cov = compute_eval_metrics(collab_model, ratings, items["item_id"].unique())
        c3, c4, c5 = st.columns(3)
        c3.metric(f"Precision@{pr['k']}", f"{pr['precision@k']:.2%}")
        c4.metric(f"Recall@{pr['k']}", f"{pr['recall@k']:.2%}")
        c5.metric("Catalog coverage", f"{cov:.2%}")
        st.caption(
            f"Evaluated on {pr['n_users_evaluated']} held-out users: for each user, 20% of their "
            "ratings were hidden and checked against the model's top-k list. Coverage is the "
            "fraction of the full 1,682-movie catalog that ever appears in a top-k list."
        )

st.markdown("---")
st.caption(
    "Built with MovieLens-100K (100,000 ratings, 943 users, 1,682 movies). "
    "Content-based uses TF-IDF + cosine similarity over genres; collaborative filtering "
    "uses SVD matrix factorization (`surprise`); hybrid blends both, leaning on content-based "
    "for cold-start users with few ratings."
)
