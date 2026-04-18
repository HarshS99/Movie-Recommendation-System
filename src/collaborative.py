"""
collaborative.py
================
Collaborative Filtering using Singular Value Decomposition (SVD) via the
`scikit-surprise` library.

The SVD model learns latent factors for users and movies from the user-item
rating matrix. We can then predict an unseen (user, movie) rating and rank
unrated movies to generate top-N recommendations.

Classes:
    CollaborativeRecommender
        .fit(ratings_df, movies_df)              - Train SVD model
        .recommend(user_id, top_n=5)             - Top-N for a user
        .predict(user_id, movie_id)              - Predict a single rating
        .cross_validate_rmse(ratings_df)         - Return mean CV RMSE
"""

import numpy as np
import pandas as pd

from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate, train_test_split

from src.preprocessor import clean_movies, clean_ratings


class CollaborativeRecommender:
    """
    Collaborative Filtering Movie Recommender using SVD matrix factorization.
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
    ) -> None:
        """
        Args:
            n_factors    (int): Number of latent factors.
            n_epochs     (int): Number of SGD iterations.
            lr_all      (float): Learning rate for all parameters.
            reg_all     (float): Regularisation term for all parameters.
            random_state (int): Reproducibility seed.
        """
        self.algo = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            random_state=random_state,
        )
        self.movies: pd.DataFrame = None
        self.ratings: pd.DataFrame = None
        self.trainset = None
        self.testset  = None
        self.all_movie_ids: list = []
        self.is_fitted: bool = False

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        test_size: float = 0.2,
    ) -> "CollaborativeRecommender":
        """
        Train the SVD model on the ratings dataset.

        Args:
            ratings   (pd.DataFrame): Raw ratings DataFrame.
            movies    (pd.DataFrame): Raw movies DataFrame.
            test_size (float): Fraction of data held out for evaluation.

        Returns:
            self
        """
        self.ratings = clean_ratings(ratings)
        self.movies  = clean_movies(movies)
        self.all_movie_ids = self.movies["movieId"].tolist()

        # Prepare Surprise Dataset
        reader  = Reader(rating_scale=(0.5, 5.0))
        dataset = Dataset.load_from_df(
            self.ratings[["userId", "movieId", "rating"]], reader
        )

        # Split into train / test
        self.trainset, self.testset = train_test_split(
            dataset, test_size=test_size, random_state=42
        )

        # Train SVD
        print("[Collaborative] Training SVD model …")
        self.algo.fit(self.trainset)
        self.is_fitted = True
        print(f"[Collaborative] Trained on {self.trainset.n_ratings:,} ratings.")
        return self

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Recommend top-N movies for a given user based on predicted ratings.

        Excludes movies the user has already rated.

        Args:
            user_id (int): Target user ID.
            top_n   (int): Number of recommendations.

        Returns:
            pd.DataFrame: Columns – title, genres, year, predicted_rating
        """
        self._check_fitted()

        # Movies the user has already rated
        rated_ids = set(
            self.ratings.loc[self.ratings["userId"] == user_id, "movieId"].tolist()
        )

        # Predict ratings for all unrated movies
        predictions = []
        for movie_id in self.all_movie_ids:
            if movie_id not in rated_ids:
                est = self.algo.predict(user_id, movie_id).est
                predictions.append((movie_id, est))

        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_preds = predictions[:top_n]

        # Map back to movie metadata
        top_ids    = [p[0] for p in top_preds]
        top_scores = [p[1] for p in top_preds]

        result = self.movies[self.movies["movieId"].isin(top_ids)][
            ["title", "genres", "year"]
        ].copy()

        # Reorder to match prediction order
        score_map = dict(zip(top_ids, top_scores))
        result["predicted_rating"] = result.apply(
            lambda row: round(score_map.get(
                self.movies.loc[self.movies["title"] == row["title"], "movieId"]
                .values[0], 0.0
            ), 4),
            axis=1,
        )
        result.sort_values("predicted_rating", ascending=False, inplace=True)
        result.reset_index(drop=True, inplace=True)
        return result

    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict the rating a user would give to a specific movie.

        Args:
            user_id  (int): User ID.
            movie_id (int): Movie ID.

        Returns:
            float: Predicted rating.
        """
        self._check_fitted()
        return self.algo.predict(user_id, movie_id).est

    # ── Evaluation ─────────────────────────────────────────────────────────────

    def cross_validate_rmse(
        self, ratings: pd.DataFrame, cv: int = 5
    ) -> float:
        """
        Perform k-fold cross-validation and return the mean RMSE.

        Args:
            ratings (pd.DataFrame): Ratings DataFrame.
            cv      (int): Number of folds.

        Returns:
            float: Mean RMSE across folds.
        """
        reader  = Reader(rating_scale=(0.5, 5.0))
        dataset = Dataset.load_from_df(
            clean_ratings(ratings)[["userId", "movieId", "rating"]], reader
        )
        results = cross_validate(
            self.algo, dataset, measures=["RMSE"], cv=cv, verbose=False
        )
        mean_rmse = float(np.mean(results["test_rmse"]))
        print(f"[Collaborative] {cv}-fold CV RMSE: {mean_rmse:.4f}")
        return mean_rmse

    def get_testset(self):
        """Return the held-out testset for external evaluation."""
        return self.testset

    def get_all_predictions(self):
        """Run the SVD model on the full testset and return predictions."""
        self._check_fitted()
        return self.algo.test(self.testset)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "Call .fit(ratings_df, movies_df) before making recommendations."
            )
