"""
recommender.py
==============
High-level public API for the Movie Recommendation System.

This module:
  - Orchestrates data loading, preprocessing and model training.
  - Persists trained models to disk (pickle) and reloads them on subsequent
    runs to avoid unnecessary re-training.
  - Exposes three simple recommendation functions used by app.py and the CLI.

Usage:
    from recommender import MovieRecommender

    rec = MovieRecommender()
    rec.load_or_train()

    # Content-based
    df = rec.recommend_by_movie("Toy Story (1995)", top_n=5)

    # Collaborative
    df = rec.recommend_for_user(user_id=1, top_n=5)

    # Hybrid
    df = rec.hybrid(user_id=1, movie_title="Toy Story (1995)", top_n=5)

    # Evaluation report
    report = rec.evaluate()
"""

import os
import pickle
import sys

import pandas as pd

# ── Path setup ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

CB_MODEL_PATH     = os.path.join(MODELS_DIR, "content_based_model.pkl")
CF_MODEL_PATH     = os.path.join(MODELS_DIR, "svd_model.pkl")
HYBRID_MODEL_PATH = os.path.join(MODELS_DIR, "hybrid_model.pkl")
EVAL_CACHE_PATH   = os.path.join(MODELS_DIR, "eval_report.pkl")

# Add project root to path for src imports
sys.path.insert(0, BASE_DIR)

from src.data_loader    import download_movielens, load_movies, load_ratings, summary_stats
from src.content_based  import ContentBasedRecommender
from src.collaborative  import CollaborativeRecommender
from src.hybrid         import HybridRecommender
from src.evaluator      import full_evaluation_report


class MovieRecommender:
    """
    Unified interface for all recommendation strategies.
    Handles model persistence automatically.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        """
        Args:
            alpha (float): Default hybrid blending weight (0=CB, 1=CF).
        """
        self.alpha   = alpha
        self.cb      = ContentBasedRecommender()
        self.cf      = CollaborativeRecommender()
        self.hybrid  = HybridRecommender(alpha=alpha)
        self.movies: pd.DataFrame = None
        self.ratings: pd.DataFrame = None
        self._eval_report: dict   = None
        self.is_ready: bool = False

    # ── Setup ──────────────────────────────────────────────────────────────────

    def load_or_train(self, force_retrain: bool = False) -> "MovieRecommender":
        """
        Load pre-trained models from disk if available, otherwise train fresh.

        Args:
            force_retrain (bool): Ignore cached models and retrain from scratch.

        Returns:
            self
        """
        # 1. Ensure dataset is present
        download_movielens()

        self.movies  = load_movies()
        self.ratings = load_ratings()

        models_exist = (
            os.path.exists(CB_MODEL_PATH)
            and os.path.exists(CF_MODEL_PATH)
            and os.path.exists(HYBRID_MODEL_PATH)
        )

        if models_exist and not force_retrain:
            print("[Recommender] Loading cached models from disk …")
            with open(CB_MODEL_PATH,     "rb") as f: self.cb     = pickle.load(f)
            with open(CF_MODEL_PATH,     "rb") as f: self.cf     = pickle.load(f)
            with open(HYBRID_MODEL_PATH, "rb") as f: self.hybrid = pickle.load(f)
            if os.path.exists(EVAL_CACHE_PATH):
                with open(EVAL_CACHE_PATH, "rb") as f:
                    self._eval_report = pickle.load(f)
            print("[Recommender] Models loaded successfully.")
        else:
            self._train_and_save()

        self.is_ready = True
        return self

    def _train_and_save(self) -> None:
        """Train all models and persist them to disk."""
        print("[Recommender] Training Content-Based model …")
        self.cb.fit(self.movies)

        print("[Recommender] Training Collaborative (SVD) model …")
        self.cf.fit(self.ratings, self.movies)

        print("[Recommender] Training Hybrid model …")
        self.hybrid.fit(self.movies, self.ratings)

        # Compute and cache evaluation metrics
        predictions = self.cf.get_all_predictions()
        self._eval_report = full_evaluation_report(predictions, k=5, threshold=3.5)

        # Save to disk
        print("[Recommender] Saving models to disk …")
        with open(CB_MODEL_PATH,     "wb") as f: pickle.dump(self.cb,     f)
        with open(CF_MODEL_PATH,     "wb") as f: pickle.dump(self.cf,     f)
        with open(HYBRID_MODEL_PATH, "wb") as f: pickle.dump(self.hybrid, f)
        with open(EVAL_CACHE_PATH,   "wb") as f: pickle.dump(self._eval_report, f)
        print("[Recommender] All models saved.")

    # ── Public recommendation API ──────────────────────────────────────────────

    def recommend_by_movie(
        self, movie_title: str, top_n: int = 5
    ) -> pd.DataFrame:
        """
        Content-based recommendations for a given movie title.

        Args:
            movie_title (str): Seed movie title.
            top_n       (int): Number of results.

        Returns:
            pd.DataFrame with columns: rank, title, genres, year, similarity_score
        """
        self._check_ready()
        result = self.cb.recommend(movie_title, top_n=top_n)
        result.insert(0, "rank", range(1, len(result) + 1))
        # Attach avg rating info
        result = self._attach_avg_rating(result)
        return result

    def recommend_for_user(
        self, user_id: int, top_n: int = 5
    ) -> pd.DataFrame:
        """
        Collaborative filtering recommendations for a given user.

        Args:
            user_id (int): Target user ID.
            top_n   (int): Number of results.

        Returns:
            pd.DataFrame with columns: rank, title, genres, year, predicted_rating
        """
        self._check_ready()
        result = self.cf.recommend(user_id, top_n=top_n)
        result.insert(0, "rank", range(1, len(result) + 1))
        result = self._attach_avg_rating(result)
        return result

    def recommend_hybrid(
        self,
        user_id: int,
        movie_title: str,
        top_n: int = 5,
        alpha: float = None,
    ) -> pd.DataFrame:
        """
        Hybrid recommendations blending content-based and collaborative scores.

        Args:
            user_id     (int):   Target user ID.
            movie_title (str):   Seed movie title.
            top_n       (int):   Number of results.
            alpha      (float):  Blend weight override (0=CB, 1=CF).

        Returns:
            pd.DataFrame with columns: rank, title, genres, year, hybrid_score
        """
        self._check_ready()
        alpha = alpha if alpha is not None else self.alpha
        result = self.hybrid.recommend(
            user_id, movie_title, top_n=top_n, alpha=alpha
        )
        result = self._attach_avg_rating(result)
        return result

    # ── Evaluation ─────────────────────────────────────────────────────────────

    def evaluate(self) -> dict:
        """
        Return the cached evaluation report. Triggers training if needed.

        Returns:
            dict: {rmse, precision, recall, f1, k, threshold}
        """
        self._check_ready()
        if self._eval_report is None:
            predictions = self.cf.get_all_predictions()
            self._eval_report = full_evaluation_report(predictions)
        return self._eval_report

    # ── Dataset helpers ────────────────────────────────────────────────────────

    def get_all_titles(self) -> list:
        """Return sorted list of all movie titles."""
        self._check_ready()
        return self.cb.get_all_titles()

    def get_dataset_stats(self) -> dict:
        """Return dataset summary statistics."""
        return summary_stats(self.movies, self.ratings)

    def get_avg_ratings(self) -> pd.DataFrame:
        """Return DataFrame of movieId → avg rating and rating count."""
        self._check_ready()
        avg = (
            self.ratings.groupby("movieId")["rating"]
            .agg(avg_rating="mean", rating_count="count")
            .reset_index()
        )
        avg["avg_rating"] = avg["avg_rating"].round(2)
        return avg

    def get_movies(self) -> pd.DataFrame:
        """Return the cleaned movies DataFrame."""
        self._check_ready()
        return self.cf.movies

    def get_ratings(self) -> pd.DataFrame:
        """Return the cleaned ratings DataFrame."""
        self._check_ready()
        return self.cf.ratings

    def get_valid_user_ids(self) -> list:
        """Return sorted list of all user IDs in the dataset."""
        self._check_ready()
        return sorted(self.ratings["userId"].unique().tolist())

    # ── Private helpers ────────────────────────────────────────────────────────

    def _check_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError("Call .load_or_train() before using the recommender.")

    def _attach_avg_rating(self, result: pd.DataFrame) -> pd.DataFrame:
        """Merge average rating and count into a recommendation result DataFrame."""
        avg = self.get_avg_ratings()
        # We need movieId to join — get it from cb.movies by title
        if "movieId" not in result.columns:
            title_to_id = dict(zip(self.cb.movies["title"], self.cb.movies["movieId"]))
            result = result.copy()
            result["movieId"] = result["title"].map(title_to_id)
        result = result.merge(avg, on="movieId", how="left")
        result.drop(columns=["movieId"], inplace=True, errors="ignore")
        return result


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rec = MovieRecommender()
    rec.load_or_train()

    print("\n" + "="*55)
    print("  Dataset Statistics")
    print("="*55)
    rec.get_dataset_stats()

    print("\n" + "="*55)
    print("  Content-Based: Recommendations for 'Toy Story (1995)'")
    print("="*55)
    cb_recs = rec.recommend_by_movie("Toy Story (1995)", top_n=5)
    print(cb_recs.to_string(index=False))

    print("\n" + "="*55)
    print("  Collaborative: Recommendations for User ID 1")
    print("="*55)
    cf_recs = rec.recommend_for_user(user_id=1, top_n=5)
    print(cf_recs.to_string(index=False))

    print("\n" + "="*55)
    print("  Hybrid: User 1 + 'Toy Story (1995)'")
    print("="*55)
    h_recs = rec.recommend_hybrid(1, "Toy Story (1995)", top_n=5)
    print(h_recs.to_string(index=False))

    print("\n" + "="*55)
    print("  Model Evaluation")
    print("="*55)
    report = rec.evaluate()
    for k, v in report.items():
        print(f"  {k:15s}: {v}")
