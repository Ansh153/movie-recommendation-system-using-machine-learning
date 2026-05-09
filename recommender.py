import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "movie_recommender.pkl"


def load_csv(filename):
    for candidate in [BASE_DIR / "templates" / filename, BASE_DIR / filename]:
        if candidate.exists():
            return pd.read_csv(candidate)
    raise FileNotFoundError(f"{filename} not found in templates/ or project root")


movies = load_csv("movies.csv")
ratings = load_csv("ratings.csv")
POSTER_FALLBACK = "https://via.placeholder.com/300x450?text=No+Poster"

movies["movieId"] = pd.to_numeric(movies.get("movieId"), errors="coerce")
ratings["movieId"] = pd.to_numeric(ratings.get("movieId"), errors="coerce")
ratings["rating"] = pd.to_numeric(ratings.get("rating"), errors="coerce")

# Keep all movies by assigning fallback IDs for bad/missing IDs.
invalid_movie_id_mask = movies["movieId"].isna()
if invalid_movie_id_mask.any():
    next_id = int(np.nanmax(movies["movieId"])) + 1 if movies["movieId"].notna().any() else 1
    movies.loc[invalid_movie_id_mask, "movieId"] = range(next_id, next_id + invalid_movie_id_mask.sum())

movies["movieId"] = movies["movieId"].astype(int)
ratings = ratings.dropna(subset=["movieId", "rating"])
ratings["movieId"] = ratings["movieId"].astype(int)
ratings = ratings[ratings["movieId"].isin(movies["movieId"])]

movies["title"] = movies.get("title", "").fillna("").astype(str).str.strip()
movies["genre"] = movies.get("genre", "").fillna("Unknown").astype(str).str.strip()
movies["description"] = movies.get("description", "").fillna("No description available").astype(str).str.strip()
movies["poster"] = movies.get("poster", "").fillna("").astype(str).str.strip()
movies["tmdb_poster"] = movies.get("tmdb_poster", "").fillna("").astype(str).str.strip()


def has_valid_poster(url):
    poster = str(url).strip().lower()
    if not poster:
        return False
    if "via.placeholder.com" in poster:
        return False
    if not (poster.startswith("http://") or poster.startswith("https://")):
        return False
    if not any(ext in poster for ext in [".jpg", ".jpeg", ".png", ".webp"]):
        return False
    # Discard obvious placeholder-like TMDB stubs such as /w1.jpg ... /w50.jpg.
    if "/w" in poster and poster.rsplit("/", 1)[-1].startswith("w"):
        filename = poster.rsplit("/", 1)[-1]
        number_part = filename.replace("w", "").split(".")[0]
        if number_part.isdigit() and int(number_part) <= 200:
            return False
    return True

# Remove duplicated movie IDs and titles safely (keep first occurrence).
movies = movies.drop_duplicates(subset=["movieId"], keep="first")
movies = movies.drop_duplicates(subset=["title"], keep="first")

avg_ratings = ratings.groupby("movieId")["rating"].mean().reset_index()
avg_ratings.rename(columns={"rating": "rating"}, inplace=True)
movies = movies.merge(avg_ratings, on="movieId", how="left")
movies["rating"] = movies["rating"].fillna(0).round(1)
# Always prefer the latest TMDB poster link; fall back only if missing.
movies["poster"] = movies["tmdb_poster"]
movies["poster"] = movies["poster"].fillna("").replace("", POSTER_FALLBACK)
movies["has_valid_poster"] = movies["poster"].apply(has_valid_poster)


def build_review(row):
    if row["rating"] >= 4.5:
        tone = "An outstanding watch with strong audience love."
    elif row["rating"] >= 4.0:
        tone = "A highly enjoyable movie with very positive feedback."
    elif row["rating"] >= 3.5:
        tone = "A solid film that works well for most viewers."
    else:
        tone = "A mixed-response title that may suit specific tastes."
    return f"{tone} {row['description']}"


movies["review"] = movies.apply(build_review, axis=1)

MOOD_GENRE_MAP = {
    "happy": ["comedy", "animation", "romance"],
    "emotional": ["drama", "romance", "biography"],
    "adventurous": ["action", "sci-fi", "fantasy", "thriller"],
    "scary": ["horror", "thriller"],
    "inspiring": ["sport", "war", "biography", "drama"],
    "relaxed": ["animation", "comedy", "family", "music"],
}

LENGTH_GENRE_HINTS = {
    "short": ["animation", "comedy"],
    "any": [],
    "long": ["drama", "war", "action", "sci-fi", "fantasy"],
}

def build_similarity_model(movie_df=movies, rating_df=ratings):
    feature_text = (
        movie_df["title"].fillna("") + " "
        + movie_df["genre"].fillna("") + " "
        + movie_df["description"].fillna("")
    )

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(feature_text)
    content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

    user_movie_matrix = rating_df.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
    ).fillna(0)

    if user_movie_matrix.empty:
        collab_similarity_df = pd.DataFrame()
    else:
        collab_similarity = cosine_similarity(user_movie_matrix.T)
        collab_similarity_df = pd.DataFrame(
            collab_similarity,
            index=user_movie_matrix.columns,
            columns=user_movie_matrix.columns,
        )

    return {
        "movie_ids": movie_df["movieId"].tolist(),
        "tfidf": tfidf,
        "content_sim": content_similarity,
        "collab_sim_df": collab_similarity_df,
    }


def load_similarity_model():
    if MODEL_PATH.exists():
        with MODEL_PATH.open("rb") as model_file:
            model = pickle.load(model_file)
        if model.get("movie_ids") == movies["movieId"].tolist():
            return model
    return build_similarity_model()


model = load_similarity_model()
content_sim = model["content_sim"]
collab_sim_df = model["collab_sim_df"]


def ensure_valid_posters(df, top_n):
    if df.empty:
        return df

    valid_df = df[df["has_valid_poster"]].copy()
    if len(valid_df) >= top_n:
        return valid_df.head(top_n)

    needed = top_n - len(valid_df)
    fallback_pool = movies[
        movies["has_valid_poster"] & ~movies["movieId"].isin(valid_df["movieId"])
    ].sort_values("rating", ascending=False)
    refill = fallback_pool.head(needed)
    return pd.concat([valid_df, refill], ignore_index=True).head(top_n)


def get_catalog_movies():
    # Show the full catalog on "show all movies" page.
    return movies.sort_values(by="rating", ascending=False)

# -------- Hybrid Recommendation -------- #
def get_recommendations(title, top_n=5):
    matches = movies[movies["title"].str.lower() == str(title).strip().lower()]
    if matches.empty:
        return ensure_valid_posters(movies.nlargest(top_n * 3, "rating"), top_n)

    movie_id = matches["movieId"].values[0]
    idx = movies[movies['movieId'] == movie_id].index[0]

    # Content scores
    content_scores = list(enumerate(content_sim[idx]))
    content_scores = sorted(content_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    content_indices = [i[0] for i in content_scores]

    # Collaborative scores (fallback to content-only if no collaborative data)
    collab_indices = []
    if movie_id in collab_sim_df.columns:
        collab_scores = collab_sim_df[movie_id].sort_values(ascending=False)[1:top_n+1]
        collab_indices = movies[movies['movieId'].isin(collab_scores.index)].index.tolist()

    # Combine both
    final_indices = list(set(content_indices + collab_indices))[:top_n]

    return ensure_valid_posters(movies.iloc[final_indices], top_n)


def get_mood_recommendations(mood, top_n=12):
    mood_key = str(mood).strip().lower()
    target_genres = MOOD_GENRE_MAP.get(mood_key, [])

    if not target_genres:
        return ensure_valid_posters(movies.nlargest(top_n * 3, "rating"), top_n)

    genre_matches = movies["genre"].str.lower().apply(
        lambda g: any(target in g for target in target_genres)
    )
    mood_movies = movies[genre_matches]

    if mood_movies.empty:
        return ensure_valid_posters(movies.nlargest(top_n * 3, "rating"), top_n)

    mood_sorted = mood_movies.sort_values(by="rating", ascending=False).head(top_n * 3)
    return ensure_valid_posters(mood_sorted, top_n)


def get_personalized_recommendations(mood, era_pref="mixed", length_pref="any", top_n=12):
    recommendations = get_mood_recommendations(mood, top_n=max(top_n * 2, 20)).copy()
    if recommendations.empty:
        return ensure_valid_posters(movies.nlargest(top_n * 3, "rating"), top_n)

    scored = recommendations.copy()
    scored["score"] = scored["rating"]

    # Era preference: no release year in dataset, so movieId is used as proxy.
    if era_pref == "classic":
        scored["score"] += (scored["movieId"].max() - scored["movieId"]) * 0.01
    elif era_pref == "recent":
        scored["score"] += scored["movieId"] * 0.01

    length_hint_genres = LENGTH_GENRE_HINTS.get(length_pref, [])
    if length_hint_genres:
        scored["score"] += scored["genre"].str.lower().apply(
            lambda g: 0.8 if any(hint in g for hint in length_hint_genres) else 0
        )

    final_df = scored.sort_values("score", ascending=False).head(top_n * 3).drop(columns=["score"])
    return ensure_valid_posters(final_df, top_n)


def get_behavior_recommendations(history_titles, top_n=12):
    titles = [str(title).strip() for title in history_titles if str(title).strip()]
    if not titles:
        return ensure_valid_posters(movies.nlargest(top_n * 3, "rating"), top_n)

    recent_titles = titles[-8:]
    weights = {}
    for idx, title in enumerate(recent_titles):
        # Recent interactions get higher influence.
        weights[title.lower()] = idx + 1

    scored_parts = []
    for title in recent_titles:
        recs = get_recommendations(title, top_n=top_n)
        if not recs.empty:
            recs = recs.copy()
            recs["behavior_score"] = recs["rating"] + weights.get(title.lower(), 1) * 0.2
            scored_parts.append(recs)

    if scored_parts:
        collected = pd.concat(scored_parts, ignore_index=True)
    else:
        collected = pd.DataFrame(columns=[*movies.columns, "behavior_score"])

    seen_titles = {t.lower() for t in titles}
    if not collected.empty:
        collected = collected[~collected["title"].str.lower().isin(seen_titles)]
        collected = collected.sort_values("behavior_score", ascending=False)
        collected = collected.drop_duplicates(subset=["movieId"], keep="first")

    # Genre affinity from user behavior.
    history_rows = movies[movies["title"].str.lower().isin(seen_titles)]
    favored_genres = history_rows["genre"].str.lower().tolist()
    if not collected.empty and favored_genres:
        collected["behavior_score"] += collected["genre"].str.lower().apply(
            lambda g: 0.8 if any(genre in g for genre in favored_genres) else 0
        )
        collected = collected.sort_values("behavior_score", ascending=False)

    if len(collected) < top_n:
        fallback = movies[~movies["title"].str.lower().isin(seen_titles)].sort_values("rating", ascending=False)
        fallback = fallback.copy()
        fallback["behavior_score"] = fallback["rating"]
        if favored_genres:
            fallback["behavior_score"] += fallback["genre"].str.lower().apply(
                lambda g: 0.5 if any(genre in g for genre in favored_genres) else 0
            )
        fallback = fallback.sort_values("behavior_score", ascending=False)
        combined = pd.concat([collected, fallback], ignore_index=True)
    else:
        combined = collected

    if "behavior_score" in combined.columns:
        combined = combined.drop(columns=["behavior_score"])
    return ensure_valid_posters(combined, top_n)
