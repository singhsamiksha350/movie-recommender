"""
data_loader.py
Loads and preprocesses the MovieLens-100K dataset (ratings, movies, users).
"""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

GENRE_COLS = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

RATING_COLS = ["user_id", "item_id", "rating", "timestamp"]

ITEM_COLS = [
    "item_id", "title", "release_date", "video_release_date", "imdb_url",
] + GENRE_COLS


def load_ratings(path: str = None) -> pd.DataFrame:
    """Load the u.data ratings file: user_id, item_id, rating, timestamp."""
    path = path or os.path.join(DATA_DIR, "u.data")
    df = pd.read_csv(path, sep="\t", names=RATING_COLS, encoding="latin-1")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def load_items(path: str = None) -> pd.DataFrame:
    """Load the u.item movie metadata file: id, title, genres (one-hot)."""
    path = path or os.path.join(DATA_DIR, "u.item")
    df = pd.read_csv(path, sep="|", names=ITEM_COLS, encoding="latin-1")
    # Clean the year out of the title, e.g. "Toy Story (1995)" -> "Toy Story", 1995
    df["year"] = df["title"].str.extract(r"\((\d{4})\)").astype("Int64")
    df["genres_list"] = df[GENRE_COLS].apply(
        lambda row: [g for g in GENRE_COLS if row[g] == 1], axis=1
    )
    df["genres_str"] = df["genres_list"].apply(lambda gs: " ".join(gs) if gs else "unknown")
    return df


def load_users(path: str = None) -> pd.DataFrame:
    """Load the u.user demographic file: id, age, gender, occupation, zip."""
    path = path or os.path.join(DATA_DIR, "u.user")
    df = pd.read_csv(
        path, sep="|", names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )
    return df


def load_all():
    """Convenience loader returning (ratings, items, users) all at once."""
    return load_ratings(), load_items(), load_users()


def rating_counts_per_item(ratings: pd.DataFrame) -> pd.Series:
    """Used for popularity fallback / cold-start ranking."""
    return ratings.groupby("item_id")["rating"].count().sort_values(ascending=False)


if __name__ == "__main__":
    ratings, items, users = load_all()
    print(f"Ratings: {ratings.shape}, Items: {items.shape}, Users: {users.shape}")
    print(items[["item_id", "title", "genres_str"]].head())
