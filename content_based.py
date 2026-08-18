"""
content_based.py
Item-based content filtering: represent movies as TF-IDF vectors over their
genres, then use cosine similarity to find "if you liked X, you'll like Y".
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentRecommender:
    def __init__(self, items: pd.DataFrame):
        """items must contain columns: item_id, title, genres_str."""
        self.items = items.reset_index(drop=True)
        self._id_to_idx = {iid: idx for idx, iid in enumerate(self.items["item_id"])}
        self._vectorizer = None
        self._sim_matrix = None

    def fit(self):
        """Build the TF-IDF matrix over genre tokens and precompute cosine similarity."""
        self._vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
        tfidf_matrix = self._vectorizer.fit_transform(self.items["genres_str"])
        # Precompute the full similarity matrix once so recommendations are instant at request time.
        self._sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        return self

    def similar_items(self, item_id: int, k: int = 10) -> pd.DataFrame:
        """Return the top-k most similar movies to a given movie_id."""
        if self._sim_matrix is None:
            raise RuntimeError("Call .fit() before requesting recommendations.")
        if item_id not in self._id_to_idx:
            return pd.DataFrame(columns=["item_id", "title", "score"])

        idx = self._id_to_idx[item_id]
        scores = self._sim_matrix[idx]
        # Exclude the movie itself, take the top-k highest-similarity movies.
        candidate_idxs = np.argsort(-scores)
        candidate_idxs = [i for i in candidate_idxs if i != idx][:k]

        result = self.items.iloc[candidate_idxs][["item_id", "title", "genres_str"]].copy()
        result["score"] = scores[candidate_idxs]
        return result.reset_index(drop=True)

    def recommend_for_user(self, liked_item_ids: list, k: int = 10) -> pd.DataFrame:
        """Aggregate similarity across everything a user liked, for a profile-based
        recommendation (used as the content-based half of the hybrid)."""
        if self._sim_matrix is None:
            raise RuntimeError("Call .fit() before requesting recommendations.")
        liked_idxs = [self._id_to_idx[i] for i in liked_item_ids if i in self._id_to_idx]
        if not liked_idxs:
            return pd.DataFrame(columns=["item_id", "title", "score"])

        # Average similarity to every liked movie = the user's "taste profile" score.
        profile_scores = self._sim_matrix[liked_idxs].mean(axis=0)
        ranked_idxs = np.argsort(-profile_scores)
        ranked_idxs = [i for i in ranked_idxs if i not in liked_idxs][:k]

        result = self.items.iloc[ranked_idxs][["item_id", "title", "genres_str"]].copy()
        result["score"] = profile_scores[ranked_idxs]
        return result.reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import load_items

    items = load_items()
    rec = ContentRecommender(items).fit()
    print("Movies similar to Toy Story (1995), item_id=1:")
    print(rec.similar_items(item_id=1, k=5))
