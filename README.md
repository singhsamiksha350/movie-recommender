# Movie Recommendation Engine

This is a movie recommender I built using the MovieLens-100K dataset
(100,000 ratings from 943 users on 1,682 movies). It uses two different
approaches and combines them into one hybrid system, with a simple
Streamlit app to try it out.

## Why I used two approaches together

I used **content-based filtering**, which looks at a movie's genres and
finds other movies with similar genres. The good part is it works even
for a movie or user with zero history. The downside is it only knows
genre similarity, not actual taste.

I also used **collaborative filtering (SVD)**, which looks at the full
ratings data and learns patterns in what people like. This gives much
better, more personal recommendations, but it doesn't work for a brand
new user who hasn't rated anything yet.

So I combined both into a hybrid model. It gives more weight to
collaborative filtering normally, but if a user has rated fewer than 5
movies, it leans more on content-based instead. This way new users still
get decent recommendations.

## Project structure

```
recsys/
├── data/                    # MovieLens-100K files (u.data, u.item, u.user)
├── src/
│   ├── data_loader.py       # loads and cleans the ratings/movies/users data
│   ├── content_based.py     # genre-based recommender (TF-IDF + cosine similarity)
│   ├── collaborative.py     # SVD model using the surprise library
│   ├── hybrid.py            # combines both models, handles cold start
│   ├── evaluate.py          # precision@k, recall@k, coverage metrics
│   └── app.py                # Streamlit app
├── requirements.txt
└── README.md
```

## How to run it

Install the requirements:

```bash
pip install -r requirements.txt
```

The MovieLens data is already in the `data/` folder (original source:
GroupLens Research, University of Minnesota).

Then start the app:

```bash
cd src
streamlit run app.py
```

It opens at `http://localhost:8501` and has 3 tabs:

1. **Because you liked...** — pick a movie, see similar ones (content-based)
2. **Recommend for a user** — pick a user ID, get hybrid or collaborative
   recommendations, and see what they've rated before
3. **Model metrics** — RMSE/MAE, and precision/recall/coverage on demand

You can also run each file on its own to test it:

```bash
cd src
python3 data_loader.py     # check the data loads fine
python3 content_based.py   # example: movies similar to Toy Story
python3 collaborative.py   # trains SVD, prints RMSE/MAE and sample recs
python3 hybrid.py          # example: hybrid recs for one user
python3 evaluate.py        # RMSE/MAE + precision@10/recall@10/coverage
```

## Results I got

| Metric       | Value |
| ------------ | ----- |
| SVD RMSE     | ~0.93 |
| SVD MAE      | ~0.74 |
| Precision@10 | ~9%   |
| Recall@10    | ~7%   |
| Coverage@10  | ~5%   |

Precision and recall look small, but that's normal here since each user
has only rated a tiny fraction of the 1,682 movies, so getting a hit in
the top 10 is genuinely hard. What matters more is comparing this against
a random or "just recommend popular movies" baseline. Coverage matters
too, since a lazy model could just recommend the same popular movies to
everyone and get 0% coverage, so ~5% means it's actually spreading
recommendations across different movies.

## Things I'd improve later

- Use more than just genres for content-based (like movie descriptions)
- Try implicit feedback instead of only explicit ratings
- Compare SVD against a simple neural network based approach
