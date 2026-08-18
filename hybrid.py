"""
hybrid.py
Combines content-based and collaborative scores with a weighted blend.
Collaborative filtering personalizes well once a user has enough ratings,
but is useless for brand-new users/items (cold start). Content-based
filtering has no such requirement since it only needs item metadata, so
blending the two covers both regimes.
"""
import pandas as pd
from content_based import ContentRecommender
from collaborative import CollaborativeRecommender


def _minmax(series: pd.Series) -> pd.Series:
    """Normalize scores to [0, 1] so content and collaborative scores are comparable."""
    lo, hi = series.min(), series.max()
    if hi == lo:
        return series * 0
    return (series - lo) / (hi - lo)


class HybridRecommender:
    def __init__(self, content_model: ContentRecommender, collab_model: CollaborativeRecommender,
                 alpha: float = 0.5):
        """alpha: weight on the collaborative score; (1 - alpha) goes to content-based.
        alpha is auto-lowered for cold-start users (see recommend_for_user)."""
        self.content_model = content_model
        self.collab_model = collab_model
        self.alpha = alpha

    def recommend_for_user(self, user_id: int, rated_item_ids: set, items: pd.DataFrame,
                            k: int = 10, cold_start_threshold: int = 5) -> pd.DataFrame:
        n_rated = len(rated_item_ids)
        # Cold-start handling: with few ratings, SVD's latent factors are unreliable,
        # so lean almost entirely on content-based similarity instead.
        alpha = self.alpha if n_rated >= cold_start_threshold else 0.1

        collab_df = self.collab_model.recommend_for_user(
            user_id, rated_item_ids, items, k=100
        ).rename(columns={"score": "collab_score"})
        content_df = self.content_model.recommend_for_user(
            list(rated_item_ids), k=100
        ).rename(columns={"score": "content_score"})

        merged = pd.merge(
            collab_df[["item_id", "title", "genres_str", "collab_score"]],
            content_df[["item_id", "content_score"]],
            on="item_id", how="outer",
        )
        merged["title"] = merged["title"].fillna(
            merged["item_id"].map(items.set_index("item_id")["title"])
        )
        merged["genres_str"] = merged["genres_str"].fillna(
            merged["item_id"].map(items.set_index("item_id")["genres_str"])
        )
        merged["collab_score"] = merged["collab_score"].fillna(merged["collab_score"].min())
        merged["content_score"] = merged["content_score"].fillna(0)

        merged["collab_norm"] = _minmax(merged["collab_score"])
        merged["content_norm"] = _minmax(merged["content_score"])
        merged["hybrid_score"] = alpha * merged["collab_norm"] + (1 - alpha) * merged["content_norm"]

        merged = merged[~merged["item_id"].isin(rated_item_ids)]
        top = merged.sort_values("hybrid_score", ascending=False).head(k)
        return top[["item_id", "title", "genres_str", "hybrid_score"]].reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import load_ratings, load_items

    ratings, items = load_ratings(), load_items()
    content_model = ContentRecommender(items).fit()
    collab_model = CollaborativeRecommender()
    collab_model.fit(ratings)

    hybrid = HybridRecommender(content_model, collab_model, alpha=0.6)

    user_id = 196
    rated = set(ratings[ratings.user_id == user_id].item_id)
    print(f"Top-5 hybrid recommendations for user {user_id} ({len(rated)} rated movies):")
    print(hybrid.recommend_for_user(user_id, rated, items, k=5))
