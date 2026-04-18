"""
hybrid.py
=========
Hybrid Recommendation System that blends Content-Based and Collaborative
Filtering scores into a single ranked list.

Blending strategy (weighted average):
    hybrid_score = alpha × collaborative_score + (1 - alpha) × content_score

Both scores are normalised to [0, 1] before blending.

Classes:
    HybridRecommender
        .fit(movies_df, ratings_df)                            - Train sub-models
        .recommend(user_id, movie_title, top_n=5, alpha=0.5)  - Hybrid top-N
"""

import numpy as np
import pandas as pd

from src.content_based    import ContentBasedRecommender
from src.collaborative    import CollaborativeRecommender
from src.preprocessor     import clean_movies, clean_ratings


class HybridRecommender:
    """
    Weighted Hybrid Recommender combining Content-Based and SVD-based
    Collaborative Filtering.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        """
        Args:
            alpha (float): Weight for collaborative score in [0, 1].
                           alpha = 1.0  → pure collaborative
                           alpha = 0.0  → pure content-based
        """
        self.alpha = alpha
        self.cb  = ContentBasedRecommender()
        self.cf  = CollaborativeRecommender()
        self.movies: pd.DataFrame = None
        self.ratings: pd.DataFrame = None
        self.is_fitted: bool = False

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(
        self,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
    ) -> "HybridRecommender":
        """
        Train both the content-based and collaborative sub-models.

        Args:
            movies  (pd.DataFrame): Raw movies DataFrame.
            ratings (pd.DataFrame): Raw ratings DataFrame.

        Returns:
            self
        """
        self.movies  = clean_movies(movies)
        self.ratings = clean_ratings(ratings)

        print("[Hybrid] Fitting Content-Based model …")
        self.cb.fit(movies)

        print("[Hybrid] Fitting Collaborative (SVD) model …")
        self.cf.fit(ratings, movies)

        self.is_fitted = True
        print("[Hybrid] Both sub-models are ready.")
        return self

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        movie_title: str,
        top_n: int = 5,
        alpha: float = None,
    ) -> pd.DataFrame:
        """
        Generate hybrid recommendations by blending both strategies.

        Algorithm:
          1. Get content-based similarity scores for all movies vs movie_title.
          2. Get collaborative predicted ratings for user_id for all movies.
          3. Normalize each to [0, 1].
          4. Blend:  score = alpha × cf_norm + (1 - alpha) × cb_norm
          5. Return top-N by blended score, excluding already-rated movies and
             the seed movie itself.

        Args:
            user_id     (int): Target user ID for collaborative component.
            movie_title (str): Seed movie for content-based component.
            top_n       (int): Number of recommendations.
            alpha     (float): Override instance alpha if provided.

        Returns:
            pd.DataFrame: Columns – title, genres, year, hybrid_score
        """
        self._check_fitted()
        alpha = alpha if alpha is not None else self.alpha

        # ── Step 1: Content-based similarity for all movies ──────────────────
        seed_idx = self.cb._resolve_index(movie_title)
        if seed_idx is None:
            raise ValueError(f"Movie '{movie_title}' not found in dataset.")

        cb_scores = self.cb.sim_matrix[seed_idx]          # shape: (n_movies,)
        cb_movie_ids = self.cb.movies["movieId"].tolist()  # aligned list

        cb_map = dict(zip(cb_movie_ids, cb_scores))        # movieId → cb score

        # ── Step 2: Collaborative predicted ratings for all movies ────────────
        rated_ids = set(
            self.ratings.loc[
                self.ratings["userId"] == user_id, "movieId"
            ].tolist()
        )

        cf_preds = {}
        for movie_id in cb_movie_ids:
            if movie_id not in rated_ids:
                cf_preds[movie_id] = self.cf.algo.predict(user_id, movie_id).est

        # Align to a common candidate set (unrated movies only)
        candidate_ids = list(cf_preds.keys())

        cb_vals = np.array([cb_map.get(mid, 0.0) for mid in candidate_ids])
        cf_vals = np.array([cf_preds[mid]            for mid in candidate_ids])

        # ── Step 3: Normalise both to [0, 1] ─────────────────────────────────
        cb_norm = _min_max_norm(cb_vals)
        cf_norm = _min_max_norm(cf_vals)

        # ── Step 4: Blend ─────────────────────────────────────────────────────
        hybrid_scores = alpha * cf_norm + (1 - alpha) * cb_norm

        # ── Step 5: Rank and return top-N ────────────────────────────────────
        ranked = sorted(
            zip(candidate_ids, hybrid_scores), key=lambda x: x[1], reverse=True
        )

        # Exclude the seed movie itself
        seed_movie_id = self.cb.movies.iloc[seed_idx]["movieId"]
        ranked = [(mid, s) for mid, s in ranked if mid != seed_movie_id][:top_n]

        top_ids    = [r[0] for r in ranked]
        top_scores = [r[1] for r in ranked]

        result = self.movies[self.movies["movieId"].isin(top_ids)][
            ["title", "genres", "year"]
        ].copy()

        score_map = dict(zip(top_ids, top_scores))
        result["hybrid_score"] = result.apply(
            lambda row: round(
                score_map.get(
                    self.movies.loc[
                        self.movies["title"] == row["title"], "movieId"
                    ].values[0],
                    0.0,
                ),
                4,
            ),
            axis=1,
        )
        result.sort_values("hybrid_score", ascending=False, inplace=True)
        result.reset_index(drop=True, inplace=True)

        # Rank column (1-indexed)
        result.insert(0, "rank", range(1, len(result) + 1))
        return result

    # ── Private helpers ────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "Call .fit(movies_df, ratings_df) before making recommendations."
            )


# ── Utility ────────────────────────────────────────────────────────────────────

def _min_max_norm(arr: np.ndarray) -> np.ndarray:
    """Normalise an array to [0, 1]. Returns zeros if all values are equal."""
    min_v, max_v = arr.min(), arr.max()
    if max_v == min_v:
        return np.zeros_like(arr, dtype=float)
    return (arr - min_v) / (max_v - min_v)
