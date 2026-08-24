"""
evaluate.py
Ranking-quality metrics beyond RMSE: precision@k, recall@k, and catalog
coverage. RMSE only tells you how close predicted *ratings* are; these
metrics tell you whether the *top-k list* you'd actually show a user is any
good, and whether the model just keeps recommending the same popular items.
"""
import random
import pandas as pd
from collections import defaultdict


def precision_recall_at_k(model, ratings: pd.DataFrame, k: int = 10, threshold: float = 4.0,
                           n_users: int = 100, seed: int = 42):
    """For a sample of users, hide their held-out ratings and check how many of the
    model's top-k predictions were movies they actually rated >= threshold ("relevant").

    Uses the trained model's own .predict_rating(user, item) so it works for any
    model exposing that interface (collaborative or hybrid-wrapped)."""
    random.seed(seed)
    user_ids = ratings["user_id"].unique().tolist()
    sample_users = random.sample(user_ids, min(n_users, len(user_ids)))

    precisions, recalls = [], []
    for uid in sample_users:
        user_ratings = ratings[ratings.user_id == uid]
        if len(user_ratings) < 2:
            continue

        # Hold out 20% of this user's ratings as the "future" ground truth.
        held_out = user_ratings.sample(frac=0.2, random_state=seed)
        relevant_items = set(held_out[held_out.rating >= threshold]["item_id"])
        if not relevant_items:
            continue

        seen_items = set(user_ratings["item_id"]) - set(held_out["item_id"])
        candidates = [iid for iid in ratings["item_id"].unique() if iid not in seen_items]
        scored = [(iid, model.predict_rating(uid, iid)) for iid in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top_k_items = {iid for iid, _ in scored[:k]}

        n_relevant_and_recommended = len(top_k_items & relevant_items)
        precisions.append(n_relevant_and_recommended / k)
        recalls.append(n_relevant_and_recommended / len(relevant_items))

    return {
        "precision@k": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall@k": sum(recalls) / len(recalls) if recalls else 0.0,
        "n_users_evaluated": len(precisions),
        "k": k,
    }


def coverage(model, ratings: pd.DataFrame, all_item_ids, k: int = 10, n_users: int = 100,
             seed: int = 42):
    """Fraction of the full item catalog that ever appears in *any* user's top-k list.
    Low coverage = the model is stuck recommending the same handful of popular items."""
    random.seed(seed)
    user_ids = ratings["user_id"].unique().tolist()
    sample_users = random.sample(user_ids, min(n_users, len(user_ids)))

    recommended_items = set()
    for uid in sample_users:
        seen_items = set(ratings[ratings.user_id == uid]["item_id"])
        candidates = [iid for iid in all_item_ids if iid not in seen_items]
        scored = [(iid, model.predict_rating(uid, iid)) for iid in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        recommended_items.update(iid for iid, _ in scored[:k])

    return len(recommended_items) / len(all_item_ids)


if __name__ == "__main__":
    from data_loader import load_ratings, load_items
    from collaborative import CollaborativeRecommender

    ratings, items = load_ratings(), load_items()
    model = CollaborativeRecommender()
    fit_metrics = model.fit(ratings)
    print(f"RMSE={fit_metrics['rmse']:.4f}  MAE={fit_metrics['mae']:.4f}")

    pr = precision_recall_at_k(model, ratings, k=10, n_users=50)
    print(f"Precision@10={pr['precision@k']:.4f}  Recall@10={pr['recall@k']:.4f} "
          f"(evaluated on {pr['n_users_evaluated']} users)")

    cov = coverage(model, ratings, items["item_id"].unique(), k=10, n_users=50)
    print(f"Catalog coverage@10 = {cov:.2%}")
