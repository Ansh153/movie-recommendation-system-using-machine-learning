from pathlib import Path
import pickle

from recommender import MODEL_PATH, build_similarity_model


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = build_similarity_model()
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)
    print(f"Saved trained recommendation model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
