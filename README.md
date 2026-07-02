# MovieLens-25M Final Hybrid Recommender App

This Streamlit app uses exported artifacts from the final MovieLens-25M hybrid recommender notebook.

## What it demonstrates

- Warm-user recommendations using precomputed EASE / Hybrid EASE+TMDb recommendations.
- Cold-start recommendations where a new user picks 3 movies.
- TMDb semantic embeddings using plot, cast, director, genre and collection metadata.
- Model dashboards for top-K metrics, RMSE, and user segments.

## Files expected

The app expects this structure:

```text
movie_recommender_app_artifacts/
├── app_users.csv
├── item_stats.csv
├── movie_content_catalog.parquet
├── movie_content_embeddings_catalog.npy
├── movie_recommender_manifest.json
├── ranking_scoreboard.csv
├── rating_rmse_scoreboard.csv
├── recs_ease.pkl
├── recs_hybrid.pkl
├── recs_popularity_bayesian.pkl
├── recs_warm_tmdb_contentprofile.pkl
└── user_bucket_eval.csv
```

The zip already includes your uploaded artifact folder.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On Windows, you can also double-click/run:

```bat
run_app.bat
```

## Project framing

Use EASE as the strong warm-user collaborative baseline, FunkSVD as the explicit rating-prediction baseline by RMSE, and Genre+Bayesian popularity as the cold-start baseline. The TMDb semantic recommender is mainly valuable for cold-start onboarding, sparse users, new movie discovery, and explainability.
