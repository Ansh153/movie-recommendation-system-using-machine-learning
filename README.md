# Movie Recommendation System Using ML

A Flask movie recommendation app with a machine learning recommender and Vercel deployment support.

## What The Model Does

The recommender combines:

- Content-based filtering with TF-IDF features from movie title, genre, and description.
- Cosine similarity to find movies with similar metadata.
- Collaborative filtering from the user/movie rating matrix.
- Mood and behavior ranking for personalized suggestions in the UI and chatbot.

The model code lives in `recommender.py`. To create a saved model artifact, run:

```bash
python train_model.py
```

This writes `models/movie_recommender.pkl`. If the file is missing, the app automatically builds the same model in memory at startup, which is useful for Vercel serverless deployments.

## Project Structure

```text
.
├── api/
│   └── index.py              # Vercel serverless Flask entry point
├── models/
│   └── .gitkeep              # Saved model folder
├── static/
│   └── style.css             # App styling
├── templates/
│   ├── index.html            # Home page
│   ├── movie.html            # Movie detail page
│   ├── movies.csv            # Movie dataset
│   ├── ratings.csv           # Ratings dataset
│   └── requirements.txt      # Local copy of dependencies
├── app.py                    # Flask routes
├── recommender.py            # ML recommendation logic
├── requirements.txt          # Vercel/Python dependencies
├── train_model.py            # Model training script
└── vercel.json               # Vercel routing/build config
```

## Run Locally

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://localhost:5000`.

## Deploy On Vercel

Install and log in to the Vercel CLI:

```bash
npm install -g vercel
vercel login
```

Deploy from the project root:

```bash
vercel
```

For production:

```bash
vercel --prod
```

Optional but recommended: set a secret key in Vercel project settings:

```text
SECRET_KEY=replace-with-a-long-random-string
```

## Main Routes

- `/` - recommendation home page
- `/movie/<title>` - movie detail and similar movies
- `/chat` - JSON chatbot recommendations
- `/track` - JSON behavior tracking for session-based recommendations
