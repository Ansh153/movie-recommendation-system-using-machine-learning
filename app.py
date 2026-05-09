import os

from flask import Flask, render_template, abort, request, jsonify, session
from recommender import (
    movies,
    get_recommendations,
    get_personalized_recommendations,
    get_behavior_recommendations,
    get_catalog_movies,
    MOOD_GENRE_MAP,
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "movie-recommender-secret-key")


def _chat_movie_payload(df, limit=8):
    if df.empty:
        return []
    top_df = df.head(limit)
    return [
        {
            "title": row["title"],
            "genre": row["genre"],
            "rating": float(row["rating"]),
            "poster": row["poster"],
            "detail_url": f"/movie/{row['title']}",
        }
        for _, row in top_df.iterrows()
    ]


def _contains_any(text, keywords):
    return any(keyword in text for keyword in keywords)


def _extract_preference_context(message):
    context = {}
    mood_match = next((m for m in MOOD_GENRE_MAP.keys() if m in message), None)
    if mood_match:
        context["mood"] = mood_match

    if _contains_any(message, ["short", "quick", "light"]):
        context["length"] = "short"
    elif _contains_any(message, ["long", "lengthy", "epic"]):
        context["length"] = "long"
    else:
        context["length"] = "any"

    if _contains_any(message, ["classic", "old"]):
        context["era"] = "classic"
    elif _contains_any(message, ["new", "latest", "recent"]):
        context["era"] = "recent"
    else:
        context["era"] = "mixed"
    return context

@app.route("/")
def home():
    selected_mood = request.args.get("mood", "").strip().lower()
    selected_era = request.args.get("era", "mixed").strip().lower()
    selected_length = request.args.get("length", "any").strip().lower()
    selected_view = request.args.get("view", "all").strip().lower()
    show_all = selected_view == "all"
    mood_movies = []
    all_movies = []
    behavior_movies = []
    view_history = session.get("view_history", [])
    if selected_mood:
        mood_movies = get_personalized_recommendations(
            selected_mood,
            era_pref=selected_era,
            length_pref=selected_length,
            top_n=12,
        ).to_dict(orient="records")
    if show_all:
        all_movies = get_catalog_movies().to_dict(orient="records")
    if view_history:
        behavior_movies = get_behavior_recommendations(view_history, top_n=12).to_dict(orient="records")
    return render_template(
        "index.html",
        movies=movies.to_dict(orient="records"),
        mood_movies=mood_movies,
        all_movies=all_movies,
        behavior_movies=behavior_movies,
        show_all=show_all,
        selected_mood=selected_mood,
        selected_era=selected_era,
        selected_length=selected_length,
        moods=sorted(MOOD_GENRE_MAP.keys()),
    )

@app.route("/movie/<title>")
def movie_detail(title):
    movie_rows = movies[movies['title'] == title]
    if movie_rows.empty:
        abort(404)
    movie = movie_rows.iloc[0]
    recommendations = get_recommendations(title)
    return render_template("movie.html",
                           movie=movie,
                           recommendations=recommendations.to_dict(orient="records"))


@app.route("/track", methods=["POST"])
def track():
    payload = request.get_json(silent=True) or {}
    title = str(payload.get("title", "")).strip()
    if not title:
        return jsonify({"ok": False}), 400

    history = [str(item).strip() for item in session.get("view_history", []) if str(item).strip()]
    history = [item for item in history if item.lower() != title.lower()]
    history.append(title)
    session["view_history"] = history[-20:]
    session.modified = True
    return jsonify({"ok": True, "count": len(session["view_history"])})


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip().lower()
    chat_state = session.get("chat_state", {})
    pending_intent = chat_state.get("pending_intent")
    view_history = session.get("view_history", [])

    if not message:
        return jsonify({
            "reply": "Tell me your situation first (mood, time, genre, or a movie you liked), then I will suggest the best options.",
            "movies": _chat_movie_payload(get_catalog_movies(), limit=6),
        })

    if pending_intent == "clarify_need":
        context = _extract_preference_context(message)
        if context.get("mood"):
            picks = get_personalized_recommendations(
                context["mood"],
                era_pref=context["era"],
                length_pref=context["length"],
                top_n=10,
            )
            session["chat_state"] = {}
            session.modified = True
            return jsonify({
                "reply": (
                    f"Got it. You feel {context['mood']} and prefer {context['length']} length, "
                    f"{context['era']} era movies. These should match your need."
                ),
                "movies": _chat_movie_payload(picks, limit=10),
            })

        session["chat_state"] = {"pending_intent": "clarify_need"}
        session.modified = True
        return jsonify({
            "reply": "I understood part of it. Please also tell me your mood (happy, emotional, adventurous, scary, inspiring, relaxed).",
            "movies": [],
        })

    if _contains_any(message, ["confused", "don't know", "dont know", "suggest me", "help me", "what should i watch", "recommend something"]):
        session["chat_state"] = {"pending_intent": "clarify_need"}
        session.modified = True
        return jsonify({
            "reply": "Sure, I can help. First tell me your mood and if you want short or long movies.",
            "movies": _chat_movie_payload(get_behavior_recommendations(view_history, top_n=6), limit=6),
        })

    mood_match = next((m for m in MOOD_GENRE_MAP.keys() if m in message), None)
    if mood_match:
        context = _extract_preference_context(message)
        picks = get_personalized_recommendations(
            mood_match,
            era_pref=context["era"],
            length_pref=context["length"],
            top_n=10,
        )
        session["chat_state"] = {}
        session.modified = True
        return jsonify({
            "reply": f"I understood your need. Here are {context['length']} {context['era']}-leaning movies for a {mood_match} mood.",
            "movies": _chat_movie_payload(picks, limit=10),
        })

    if "top" in message or "best" in message or "popular" in message:
        picks = get_behavior_recommendations(view_history, top_n=10) if view_history else get_catalog_movies()
        return jsonify({
            "reply": "Here are the best picks, prioritized by your viewing behavior.",
            "movies": _chat_movie_payload(picks, limit=10),
        })

    for genre in sorted(set(movies["genre"].str.lower().tolist())):
        if genre and genre in message:
            picks = movies[movies["genre"].str.lower().str.contains(genre)].sort_values("rating", ascending=False)
            session["chat_state"] = {}
            session.modified = True
            return jsonify({
                "reply": f"Understood, you want {genre}. I picked the strongest options for that genre.",
                "movies": _chat_movie_payload(picks, limit=10),
            })

    title_match = movies[movies["title"].str.lower().apply(lambda t: t in message or message in t)]
    if not title_match.empty:
        base_title = title_match.iloc[0]["title"]
        picks = get_recommendations(base_title, top_n=10)
        session["chat_state"] = {}
        session.modified = True
        return jsonify({
            "reply": f"Great reference. If {base_title} fits your taste, these should match too.",
            "movies": _chat_movie_payload(picks, limit=10),
        })

    if view_history:
        picks = get_behavior_recommendations(view_history, top_n=8)
        return jsonify({
            "reply": "I could not map that exactly, so I used your behavior history to suggest relevant movies.",
            "movies": _chat_movie_payload(picks, limit=8),
        })

    return jsonify({
        "reply": "I need one more detail: your mood, preferred genre, or one movie you liked.",
        "movies": _chat_movie_payload(get_catalog_movies(), limit=6),
    })

if __name__ == "__main__":
    app.run(debug=True)
