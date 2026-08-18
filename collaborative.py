"""
collaborative.py
User-based collaborative filtering via matrix factorization (SVD), using
the `surprise` library. Learns latent taste factors from the user-item
rating matrix and predicts a rating for any (user, item) pair.
"""
import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split


class CollaborativeRecommender:
    def __init__(self, n_factors: int = 50, n_epochs: int = 20, random_state: int = 42):
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=random_state)
        self._trainset = None
        self._all_item_ids = None

    def fit(self, ratings: pd.DataFrame, test_size: float = 0.2):
        """Fit SVD on a train split of the ratings and hold out a test split for RMSE."""
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(ratings[["user_id", "item_id", "rating"]], reader)
        trainset, testset = train_test_split(data, test_size=test_size, random_state=42)

        self.model.fit(trainset)
        self._trainset = trainset
        self._all_item_ids = ratings["item_id"].unique()

        predictions = self.model.test(testset)
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
        return {"rmse": rmse, "mae": mae, "n_test": len(testset)}

    def predict_rating(self, user_id: int, item_id: int) -> float:
        """Predict how a user would rate a single movie (1-5)."""
        return self.model.predict(user_id, item_id).est

    def recommend_for_user(self, user_id: int, rated_item_ids: set, items: pd.DataFrame,
                            k: int = 10) -> pd.DataFrame:
        """Score every movie the user hasn't rated yet and return the top-k."""
        candidates = [iid for iid in self._all_item_ids if iid not in rated_item_ids]
        preds = [(iid, self.predict_rating(user_id, iid)) for iid in candidates]
        preds.sort(key=lambda x: x[1], reverse=True)
        top = preds[:k]

        top_ids = [iid for iid, _ in top]
        scores = dict(top)
        result = items[items["item_id"].isin(top_ids)][["item_id", "title", "genres_str"]].copy()
        result["score"] = result["item_id"].map(scores)
        return result.sort_values("score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import load_ratings, load_items

    ratings, items = load_ratings(), load_items()
    rec = CollaborativeRecommender()
    metrics = rec.fit(ratings)
    print(f"SVD RMSE={metrics['rmse']:.4f}  MAE={metrics['mae']:.4f}  (n_test={metrics['n_test']})")

    user_id = 196
    rated = set(ratings[ratings.user_id == user_id].item_id)
    print(f"\nTop-5 collaborative recommendations for user {user_id}:")
    print(rec.recommend_for_user(user_id, rated, items, k=5))
