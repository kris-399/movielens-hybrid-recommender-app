# ============================================================
# MovieLens-25M Final Hybrid Recommender Streamlit App
# Collaborative Filtering + TMDb Semantic Cold Start
# ============================================================

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except Exception:  # pragma: no cover
    px = None


# ------------------------------------------------------------
# Page config
# ------------------------------------------------------------
st.set_page_config(
    page_title="MovieLens-25M Hybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = APP_DIR / "movie_recommender_app_artifacts"


# ------------------------------------------------------------
# Small utilities
# ------------------------------------------------------------
def safe_read_json(path: Path, default=None):
    if default is None:
        default = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def split_pipe(x) -> List[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [p.strip() for p in str(x).split("|") if p.strip()]


def norm01(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0).astype(float)
    mn, mx = float(s.min()), float(s.max())
    if mx - mn < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)


def format_float(x, digits=4):
    try:
        if pd.isna(x):
            return ""
        return f"{float(x):.{digits}f}"
    except Exception:
        return ""


def first_nonempty(*vals, default=""):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip():
            return v
    return default


# ------------------------------------------------------------
# Loading
# ------------------------------------------------------------
@st.cache_data(show_spinner="Loading artifact manifest...")
def load_manifest(artifact_dir_str: str) -> dict:
    artifact_dir = Path(artifact_dir_str)
    return safe_read_json(artifact_dir / "movie_recommender_manifest.json", {})


@st.cache_data(show_spinner="Loading movie catalog...")
def load_catalog(artifact_dir_str: str) -> pd.DataFrame:
    artifact_dir = Path(artifact_dir_str)
    catalog_path = artifact_dir / "movie_content_catalog.parquet"
    if not catalog_path.exists():
        catalog_path = artifact_dir / "movie_content_features.parquet"
    df = pd.read_parquet(catalog_path)

    # Keep app robust to missing columns.
    required_text_cols = [
        "title", "tmdb_title", "genres", "genres_tmdb", "directors", "writers", "top_cast",
        "collection_name", "overview", "tagline", "poster_url", "backdrop_url", "content_text",
    ]
    for c in required_text_cols:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)

    for c in ["movieId", "iid"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    if "year" not in df.columns:
        df["year"] = np.nan
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    numeric_cols = ["popularity_tmdb", "vote_average_tmdb", "vote_count_tmdb", "runtime"]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # App label for selectboxes.
    df["display_title"] = df["title"].fillna("").astype(str)
    df["display_meta"] = (
        df["display_title"]
        + "  ·  "
        + df["genres"].fillna("").astype(str).str.replace("|", ", ", regex=False)
    )
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading content embeddings...")
def load_embeddings(artifact_dir_str: str) -> np.ndarray:
    artifact_dir = Path(artifact_dir_str)
    emb_path = artifact_dir / "movie_content_embeddings_catalog.npy"
    if not emb_path.exists():
        emb_path = artifact_dir / "movie_content_embeddings.npy"
    emb = np.load(emb_path)
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    emb = emb / norms
    return emb


@st.cache_data(show_spinner="Loading tables...")
def load_csv_tables(artifact_dir_str: str) -> Dict[str, pd.DataFrame]:
    artifact_dir = Path(artifact_dir_str)
    out = {}
    for name in [
        "ranking_scoreboard.csv",
        "rating_rmse_scoreboard.csv",
        "user_bucket_eval.csv",
        "item_stats.csv",
        "app_users.csv",
    ]:
        p = artifact_dir / name
        if p.exists():
            try:
                out[name] = pd.read_csv(p)
            except Exception:
                out[name] = pd.DataFrame()
        else:
            out[name] = pd.DataFrame()
    return out


@st.cache_resource(show_spinner="Loading precomputed recommendations...")
def load_recommendation_pickles(artifact_dir_str: str) -> Dict[str, dict]:
    artifact_dir = Path(artifact_dir_str)
    file_map = {
        "Hybrid_EASE_TMDB": "recs_hybrid.pkl",
        "EASE": "recs_ease.pkl",
        "Warm_TMDB_ContentProfile": "recs_warm_tmdb_contentprofile.pkl",
        "Popularity_Bayesian": "recs_popularity_bayesian.pkl",
    }
    recs = {}
    for model_name, fname in file_map.items():
        p = artifact_dir / fname
        if p.exists():
            try:
                with open(p, "rb") as f:
                    recs[model_name] = pickle.load(f)
            except Exception as e:
                st.warning(f"Could not load {fname}: {e}")
    return recs


# ------------------------------------------------------------
# Feature engineering for content recommendations
# ------------------------------------------------------------
def build_movie_maps(catalog: pd.DataFrame):
    movieid_to_pos = {
        int(mid): i for i, mid in enumerate(catalog["movieId"].dropna().astype(int).values)
    }
    return movieid_to_pos


def selected_profile(catalog: pd.DataFrame, selected_positions: Sequence[int]) -> dict:
    sub = catalog.iloc[list(selected_positions)].copy()

    genre_set = set()
    director_set = set()
    cast_set = set()
    collection_set = set()

    for _, r in sub.iterrows():
        genre_set.update(split_pipe(r.get("genres_tmdb", "")))
        genre_set.update(split_pipe(r.get("genres", "")))
        director_set.update(split_pipe(r.get("directors", "")))
        cast_set.update(split_pipe(r.get("top_cast", ""))[:12])
        cn = str(r.get("collection_name", "")).strip()
        if cn:
            collection_set.add(cn)

    # Detect if the onboarding selection is strongly franchise-focused.
    selected_collections = [str(x).strip() for x in sub.get("collection_name", pd.Series(dtype=str)).tolist() if str(x).strip()]
    franchise_heavy = False
    if selected_collections:
        vc = pd.Series(selected_collections).value_counts()
        franchise_heavy = bool(vc.iloc[0] >= 2)

    years = pd.to_numeric(sub.get("year", pd.Series(dtype=float)), errors="coerce").dropna().values
    mean_year = float(np.mean(years)) if len(years) else np.nan

    return {
        "genres": genre_set,
        "directors": director_set,
        "cast": cast_set,
        "collections": collection_set,
        "franchise_heavy": franchise_heavy,
        "mean_year": mean_year,
        "selected_titles": sub["title"].tolist(),
    }


def overlap_score(candidate_value: str, selected_set: set, max_norm: float = 3.0) -> float:
    cand = set(split_pipe(candidate_value))
    if not cand or not selected_set:
        return 0.0
    return min(len(cand & selected_set) / max_norm, 1.0)


def genre_overlap_score(row: pd.Series, selected_genres: set) -> float:
    cand = set(split_pipe(row.get("genres_tmdb", ""))) | set(split_pipe(row.get("genres", "")))
    if not cand or not selected_genres:
        return 0.0
    return len(cand & selected_genres) / max(len(cand | selected_genres), 1)


def explain_candidate(row: pd.Series, profile: dict, similarity: Optional[float] = None) -> List[str]:
    reasons = []
    cn = str(row.get("collection_name", "")).strip()
    if cn and cn in profile["collections"]:
        reasons.append(f"same franchise/collection: {cn}")

    cand_directors = set(split_pipe(row.get("directors", "")))
    shared_directors = sorted(cand_directors & profile["directors"])
    if shared_directors:
        reasons.append("same director: " + ", ".join(shared_directors[:2]))

    cand_cast = set(split_pipe(row.get("top_cast", "")))
    shared_cast = sorted(cand_cast & profile["cast"])
    if shared_cast:
        reasons.append("shared cast: " + ", ".join(shared_cast[:3]))

    cand_genres = set(split_pipe(row.get("genres_tmdb", ""))) | set(split_pipe(row.get("genres", "")))
    shared_genres = sorted(cand_genres & profile["genres"])
    if shared_genres:
        reasons.append("genre match: " + ", ".join(shared_genres[:4]))

    if similarity is not None:
        reasons.append(f"semantic similarity: {similarity:.3f}")

    if not reasons:
        reasons.append("similar metadata profile")
    return reasons[:4]


def diversify_results(df: pd.DataFrame, top_n: int, franchise_heavy: bool = False) -> pd.DataFrame:
    rows = []
    collection_counts = {}
    director_counts = {}
    max_collection = 8 if franchise_heavy else 4
    max_director = 5 if franchise_heavy else 4

    for _, row in df.iterrows():
        cn = str(row.get("collection_name", "")).strip()
        directors = split_pipe(row.get("directors", ""))
        primary_director = directors[0] if directors else ""

        if cn and collection_counts.get(cn, 0) >= max_collection:
            continue
        if primary_director and director_counts.get(primary_director, 0) >= max_director:
            continue

        rows.append(row)
        if cn:
            collection_counts[cn] = collection_counts.get(cn, 0) + 1
        if primary_director:
            director_counts[primary_director] = director_counts.get(primary_director, 0) + 1
        if len(rows) >= top_n:
            break

    if not rows:
        return df.head(top_n)
    return pd.DataFrame(rows)


def content_recommend(
    catalog: pd.DataFrame,
    embeddings: np.ndarray,
    selected_movie_ids: Sequence[int],
    top_n: int = 20,
    mode: str = "balanced",
) -> pd.DataFrame:
    movieid_to_pos = build_movie_maps(catalog)
    positions = [movieid_to_pos[int(mid)] for mid in selected_movie_ids if int(mid) in movieid_to_pos]
    if not positions:
        return pd.DataFrame()

    user_vec = embeddings[positions].mean(axis=0)
    user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-9)
    sims = embeddings @ user_vec

    profile = selected_profile(catalog, positions)
    out = catalog.copy()
    out["content_similarity"] = sims.astype(float)

    selected_set = set(int(x) for x in selected_movie_ids)
    out = out[~out["movieId"].astype(int).isin(selected_set)].copy()

    out["same_collection"] = out["collection_name"].apply(
        lambda x: 1.0 if str(x).strip() and str(x).strip() in profile["collections"] else 0.0
    )
    out["director_overlap"] = out["directors"].apply(lambda x: overlap_score(x, profile["directors"], 1.0))
    out["cast_overlap"] = out["top_cast"].apply(lambda x: overlap_score(x, profile["cast"], 3.0))
    out["genre_overlap"] = out.apply(lambda r: genre_overlap_score(r, profile["genres"]), axis=1)

    out["pop_score"] = norm01(np.log1p(pd.to_numeric(out["popularity_tmdb"], errors="coerce").fillna(0)))
    out["vote_count_score"] = norm01(np.log1p(pd.to_numeric(out["vote_count_tmdb"], errors="coerce").fillna(0)))
    out["rating_score"] = (pd.to_numeric(out["vote_average_tmdb"], errors="coerce").fillna(0) / 10.0).clip(0, 1)

    if math.isfinite(profile["mean_year"]):
        out["year_match"] = 1.0 - (pd.to_numeric(out["year"], errors="coerce").fillna(profile["mean_year"]) - profile["mean_year"]).abs().clip(0, 40) / 40.0
    else:
        out["year_match"] = 0.5

    # Weighting presets.
    if mode == "franchise" or profile["franchise_heavy"]:
        weights = dict(sim=0.45, collection=0.25, director=0.07, cast=0.08, genre=0.07, pop=0.04, rating=0.03, year=0.01)
    elif mode == "hidden_gems":
        weights = dict(sim=0.55, collection=0.10, director=0.07, cast=0.07, genre=0.09, pop=0.00, rating=0.06, year=0.06)
    elif mode == "mainstream":
        weights = dict(sim=0.45, collection=0.12, director=0.05, cast=0.07, genre=0.08, pop=0.12, rating=0.08, year=0.03)
    else:  # balanced
        weights = dict(sim=0.50, collection=0.15, director=0.07, cast=0.08, genre=0.08, pop=0.05, rating=0.05, year=0.02)

    out["final_score"] = (
        weights["sim"] * out["content_similarity"]
        + weights["collection"] * out["same_collection"]
        + weights["director"] * out["director_overlap"]
        + weights["cast"] * out["cast_overlap"]
        + weights["genre"] * out["genre_overlap"]
        + weights["pop"] * out["pop_score"]
        + weights["rating"] * out["rating_score"]
        + weights["year"] * out["year_match"]
    )

    out = out.sort_values("final_score", ascending=False)
    out = diversify_results(out, top_n=top_n, franchise_heavy=profile["franchise_heavy"] or mode == "franchise")
    out["explanation"] = [
        "; ".join(explain_candidate(r, profile, float(r.get("content_similarity", np.nan))))
        for _, r in out.iterrows()
    ]
    return out.head(top_n).reset_index(drop=True)


# ------------------------------------------------------------
# Display helpers
# ------------------------------------------------------------
def movie_card(row: pd.Series, rank: Optional[int] = None, score_col: str = "final_score"):
    title = str(row.get("title", "Unknown title"))
    year = row.get("year", "")
    genres = str(first_nonempty(row.get("genres_tmdb", ""), row.get("genres", ""))).replace("|", ", ")
    director = str(row.get("directors", "")).replace("|", ", ")
    cast = ", ".join(split_pipe(row.get("top_cast", ""))[:5])
    collection = str(row.get("collection_name", "")).strip()
    poster = str(row.get("poster_url", "")).strip()
    overview = str(row.get("overview", "")).strip()
    if len(overview) > 260:
        overview = overview[:260].rsplit(" ", 1)[0] + "..."
    score = row.get(score_col, row.get("score", np.nan))

    left, right = st.columns([1, 4], vertical_alignment="top")
    with left:
        if poster.startswith("http"):
            st.image(poster, width=120)
        else:
            st.write("🎬")
    with right:
        header = f"**{rank}. {title}**" if rank is not None else f"**{title}**"
        st.markdown(header)
        meta_bits = []
        if not pd.isna(year):
            try:
                meta_bits.append(str(int(float(year))))
            except Exception:
                pass
        if genres:
            meta_bits.append(genres)
        if collection:
            meta_bits.append(f"Collection: {collection}")
        st.caption(" · ".join(meta_bits))
        if director:
            st.write(f"**Director:** {director}")
        if cast:
            st.write(f"**Cast:** {cast}")
        if overview:
            st.write(overview)
        if "explanation" in row and str(row["explanation"]).strip():
            st.info("Why: " + str(row["explanation"]))
        if not pd.isna(score):
            st.caption(f"Score: {format_float(score, 4)}")


def show_recommendation_list(df: pd.DataFrame, top_n: int = 10, score_col: str = "final_score"):
    if df is None or df.empty:
        st.warning("No recommendations available for this selection.")
        return
    for i, (_, row) in enumerate(df.head(top_n).iterrows(), start=1):
        movie_card(row, rank=i, score_col=score_col)
        st.divider()


def recs_to_dataframe(recs_obj: dict, user_id: int, catalog: pd.DataFrame) -> pd.DataFrame:
    rec = recs_obj.get(int(user_id)) or recs_obj.get(str(user_id))
    if rec is None:
        return pd.DataFrame()
    mids = rec.get("movieIds", []) if isinstance(rec, dict) else []
    scores = rec.get("scores", []) if isinstance(rec, dict) else []
    df = pd.DataFrame({"movieId": mids, "score": scores})
    if df.empty:
        return df
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce").astype("Int64")
    merged = df.merge(catalog, on="movieId", how="left", suffixes=("", "_movie"))
    return merged


# ------------------------------------------------------------
# Sidebar and shared data
# ------------------------------------------------------------
st.sidebar.title("🎬 MovieLens-25M")
st.sidebar.caption("Hybrid Recommender App")
artifact_dir = st.sidebar.text_input("Artifact folder", value=str(DEFAULT_ARTIFACT_DIR))
artifact_path = Path(artifact_dir)

if not artifact_path.exists():
    st.error(f"Artifact folder not found: {artifact_path}")
    st.stop()

manifest = load_manifest(str(artifact_path))
catalog = load_catalog(str(artifact_path))
embeddings = load_embeddings(str(artifact_path))
tables = load_csv_tables(str(artifact_path))
precomputed_recs = load_recommendation_pickles(str(artifact_path))

# Safety: catalog and embeddings should align. If content_features was loaded accidentally, keep common length.
if len(catalog) != len(embeddings):
    n = min(len(catalog), len(embeddings))
    st.sidebar.warning(f"Catalog/embedding length mismatch. Using first {n} rows.")
    catalog = catalog.iloc[:n].reset_index(drop=True)
    embeddings = embeddings[:n]

page = st.sidebar.radio(
    "Pages",
    [
        "🏠 Overview",
        "🧊 New User: Pick Movies",
        "👤 Existing User Recommendations",
        "🔎 Movie Explorer",
        "📊 Model Comparison",
        "📉 RMSE Dashboard",
        "🧩 User Segment Analysis",
        "📦 Artifact Health",
    ],
)

st.sidebar.divider()
st.sidebar.write("**Loaded artifacts**")
st.sidebar.caption(f"Movies in app catalog: {len(catalog):,}")
st.sidebar.caption(f"Embeddings: {embeddings.shape[0]:,} × {embeddings.shape[1]:,}")
st.sidebar.caption(f"Precomputed models: {len(precomputed_recs)}")


# ------------------------------------------------------------
# Page: Overview
# ------------------------------------------------------------
if page == "🏠 Overview":
    st.title("🎬 MovieLens-25M Hybrid Recommender")
    st.markdown(
        """
This app demonstrates a completed recommender-system pipeline:

- **Warm users:** collaborative filtering recommendations from EASE / Hybrid EASE+TMDb.
- **Cold users:** onboarding-style recommendation from one or more selected movies using TMDb semantic embeddings.
- **Matrix-factor baselines:** FunkSVD for RMSE and Implicit ALS for top-K ranking.
- **Explainability:** recommendations show franchise, director, cast, genre, and semantic similarity reasons.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Catalog movies", f"{len(catalog):,}")
    c2.metric("Embedding dim", f"{embeddings.shape[1]:,}")
    c3.metric("App users", f"{len(tables.get('app_users.csv', pd.DataFrame())):,}")
    c4.metric("Models", f"{len(manifest.get('models', [])) or len(precomputed_recs)}")

    st.subheader("Project story")
    st.success(
        "FunkSVD is used for explicit rating prediction, EASE is the strongest pure collaborative top-K baseline, "
        "and TMDb semantic embeddings enable cold-start onboarding and explainable content-based discovery."
    )

    rs = tables.get("ranking_scoreboard.csv", pd.DataFrame())
    if not rs.empty:
        st.subheader("Top test models by NDCG@20")
        view = rs[(rs["split"] == "test") & (rs["K"] == 20)].sort_values("NDCG@K", ascending=False)
        st.dataframe(view, use_container_width=True, hide_index=True)

    st.subheader("How to use")
    st.markdown(
        """
1. Use **New User: Pick Movies** to simulate a Netflix-style onboarding flow with 1 or more liked movies.
2. Use **Existing User Recommendations** to view precomputed EASE/Hybrid recommendations for MovieLens users.
3. Use **Movie Explorer** to find semantically similar movies.
4. Use dashboard pages to show model performance in your project demo.
        """
    )


# ------------------------------------------------------------
# Page: Cold-start onboarding
# ------------------------------------------------------------
elif page == "🧊 New User: Pick Movies":
    st.title("🧊 New User Cold-Start: Pick Movies")
    st.write(
        "Select one or more movies a new user likes. The app builds a semantic taste profile using TMDb metadata embeddings "
        "and reranks candidates by collection, director, cast, genre, popularity, rating, and year match."
    )

    search = st.text_input("Search catalog", value="")
    options_df = catalog
    if search.strip():
        mask = catalog["title"].str.contains(search.strip(), case=False, na=False)
        options_df = catalog[mask].head(500)

    id_to_label = {
        int(r.movieId): f"{r.title}  |  {str(r.genres).replace('|', ', ')}"
        for r in options_df.itertuples()
        if not pd.isna(r.movieId)
    }

    selected = st.multiselect(
        "Pick one or more movies the user likes",
        options=list(id_to_label.keys()),
        format_func=lambda mid: id_to_label.get(int(mid), str(mid)),
        help="Works with 1 movie, 3 movies, or many movies. More selections usually create a broader taste profile.",
    )

    col_a, col_b, col_c = st.columns([1, 1, 1])
    top_n = col_a.slider("Number of recommendations", 5, 50, 20, step=5)
    mode = col_b.selectbox("Rerank mode", ["balanced", "franchise", "mainstream", "hidden_gems"], index=0)
    show_selected = col_c.checkbox("Show selected movie cards", value=False)

    if selected:
        st.caption(f"Selected {len(selected)} movie(s).")

    if selected:
        if show_selected:
            st.subheader("Selected movies")
            selected_rows = catalog[catalog["movieId"].astype(int).isin([int(x) for x in selected])]
            show_recommendation_list(selected_rows, top_n=len(selected_rows), score_col="popularity_tmdb")

    if st.button("Recommend for new user", type="primary", disabled=len(selected) < 1):
        rec_df = content_recommend(catalog, embeddings, selected, top_n=top_n, mode=mode)
        st.subheader("Recommendations")
        show_recommendation_list(rec_df, top_n=top_n, score_col="final_score")
        with st.expander("Show raw recommendation table"):
            cols = [
                "movieId", "title", "year", "genres", "directors", "top_cast", "collection_name",
                "content_similarity", "same_collection", "director_overlap", "cast_overlap", "genre_overlap", "final_score", "explanation"
            ]
            st.dataframe(rec_df[[c for c in cols if c in rec_df.columns]], use_container_width=True, hide_index=True)

    st.info("Try one movie for 'more like this', or multiple movies for a blended taste profile: Avengers + Age of Ultron + Infinity War, or Casino Royale + Skyfall + Spectre.")


# ------------------------------------------------------------
# Page: Existing user recommendations
# ------------------------------------------------------------
elif page == "👤 Existing User Recommendations":
    st.title("👤 Existing User Recommendations")
    st.write("View precomputed recommendations for warm MovieLens users.")

    users = tables.get("app_users.csv", pd.DataFrame())
    if users.empty:
        st.error("app_users.csv was not found.")
        st.stop()

    user_labels = {
        int(r.userId): f"User {int(r.userId)}  ·  {int(r.train_positive_count)} positives  ·  {r.bucket}"
        for r in users.itertuples()
    }

    col1, col2, col3 = st.columns([2, 2, 1])
    model_name = col1.selectbox("Model", list(precomputed_recs.keys()), index=0 if precomputed_recs else None)
    user_id = col2.selectbox("User", list(user_labels.keys()), format_func=lambda x: user_labels[int(x)])
    top_n = col3.slider("Top N", 5, 50, 20, step=5, key="existing_topn")

    if not precomputed_recs:
        st.error("No precomputed recommendation pickle files were loaded.")
        st.stop()

    rec_df = recs_to_dataframe(precomputed_recs[model_name], int(user_id), catalog)
    if rec_df.empty:
        st.warning("No recommendations found for this user/model.")
    else:
        st.subheader(f"{model_name} recommendations for user {user_id}")
        show_recommendation_list(rec_df.head(top_n), top_n=top_n, score_col="score")
        with st.expander("Show raw table"):
            cols = ["movieId", "title", "year", "genres", "directors", "collection_name", "score", "popularity_tmdb", "vote_average_tmdb"]
            st.dataframe(rec_df[[c for c in cols if c in rec_df.columns]].head(top_n), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# Page: Movie explorer
# ------------------------------------------------------------
elif page == "🔎 Movie Explorer":
    st.title("🔎 Movie Explorer")
    st.write("Search a movie and find nearby movies in TMDb semantic embedding space.")

    query = st.text_input("Search movie", value="Forrest Gump")
    matches = catalog[catalog["title"].str.contains(query, case=False, na=False)].copy() if query.strip() else catalog.head(200).copy()
    matches = matches.head(200)

    if matches.empty:
        st.warning("No matching movies.")
        st.stop()

    options = {int(r.movieId): f"{r.title}  |  {str(r.genres).replace('|', ', ')}" for r in matches.itertuples()}
    movie_id = st.selectbox("Choose movie", list(options.keys()), format_func=lambda x: options[int(x)])
    top_n = st.slider("Similar movies", 5, 50, 20, step=5, key="explorer_topn")

    movieid_to_pos = build_movie_maps(catalog)
    pos = movieid_to_pos.get(int(movie_id))
    if pos is None:
        st.error("Selected movie is not in embedding catalog.")
        st.stop()

    selected_row = catalog.iloc[[pos]]
    st.subheader("Selected movie")
    show_recommendation_list(selected_row, top_n=1, score_col="popularity_tmdb")

    rec_df = content_recommend(catalog, embeddings, [int(movie_id)], top_n=top_n, mode="balanced")
    st.subheader("Similar movies")
    show_recommendation_list(rec_df, top_n=top_n, score_col="final_score")


# ------------------------------------------------------------
# Page: Model comparison
# ------------------------------------------------------------
elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison Dashboard")
    rs = tables.get("ranking_scoreboard.csv", pd.DataFrame())
    if rs.empty:
        st.error("ranking_scoreboard.csv not found.")
        st.stop()

    col1, col2 = st.columns(2)
    split = col1.selectbox("Split", sorted(rs["split"].unique()), index=list(sorted(rs["split"].unique())).index("test") if "test" in set(rs["split"]) else 0)
    k = col2.selectbox("K", sorted(rs["K"].unique()), index=1 if len(sorted(rs["K"].unique())) > 1 else 0)

    view = rs[(rs["split"] == split) & (rs["K"] == k)].copy()
    view = view.sort_values("NDCG@K", ascending=False)

    st.subheader(f"Ranking metrics: {split}, K={k}")
    st.dataframe(view, use_container_width=True, hide_index=True)

    if px is not None and not view.empty:
        fig = px.bar(view, x="model", y="NDCG@K", text="NDCG@K", title="NDCG comparison")
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(view, x="model", y="HR@K", text="HR@K", title="Hit Rate comparison")
        fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig2.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.bar_chart(view.set_index("model")[["NDCG@K", "HR@K"]])

    st.info(
        "Use EASE as the strong warm-user baseline. Use Genre+Bayesian popularity as the cold-start baseline. "
        "The TMDb embedding model is mainly judged on cold-start and explainability."
    )


# ------------------------------------------------------------
# Page: RMSE
# ------------------------------------------------------------
elif page == "📉 RMSE Dashboard":
    st.title("📉 Explicit Rating RMSE Dashboard")
    rmse = tables.get("rating_rmse_scoreboard.csv", pd.DataFrame())
    if rmse.empty:
        st.error("rating_rmse_scoreboard.csv not found.")
        st.stop()

    split = st.selectbox("Split", sorted(rmse["split"].unique()), index=list(sorted(rmse["split"].unique())).index("test") if "test" in set(rmse["split"]) else 0)
    view = rmse[rmse["split"] == split].sort_values("RMSE")
    st.dataframe(view, use_container_width=True, hide_index=True)

    if px is not None:
        fig = px.bar(view, x="model", y="RMSE", text="RMSE", title=f"RMSE on {split}")
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(view.set_index("model")[["RMSE"]])

    st.success("Interpretation: FunkSVD is expected to win RMSE because it is trained for explicit rating prediction.")


# ------------------------------------------------------------
# Page: User bucket analysis
# ------------------------------------------------------------
elif page == "🧩 User Segment Analysis":
    st.title("🧩 Sparse / Light / Medium / Heavy User Analysis")
    bucket = tables.get("user_bucket_eval.csv", pd.DataFrame())
    if bucket.empty:
        st.error("user_bucket_eval.csv not found.")
        st.stop()

    st.dataframe(bucket.sort_values(["split", "NDCG@K"], ascending=[True, False]), use_container_width=True, hide_index=True)

    if px is not None:
        fig = px.bar(bucket, x="split", y="NDCG@K", color="model", barmode="group", title="NDCG@20 by user segment")
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    else:
        pivot = bucket.pivot_table(index="split", columns="model", values="NDCG@K")
        st.bar_chart(pivot)

    st.info("For the final report: discuss cold/sparse/warm users separately instead of relying only on one global metric.")


# ------------------------------------------------------------
# Page: Artifact health
# ------------------------------------------------------------
elif page == "📦 Artifact Health":
    st.title("📦 Artifact Health")
    st.write("Use this page to confirm that all files needed by the app loaded correctly.")

    health_rows = []
    for p in sorted(artifact_path.iterdir()):
        if p.is_file():
            health_rows.append({"file": p.name, "size_MB": p.stat().st_size / (1024 ** 2)})
    st.dataframe(pd.DataFrame(health_rows), use_container_width=True, hide_index=True)

    st.subheader("Manifest")
    st.json(manifest)

    st.subheader("Catalog columns")
    st.write(catalog.columns.tolist())

    st.subheader("Catalog sample")
    st.dataframe(catalog.head(20), use_container_width=True)
