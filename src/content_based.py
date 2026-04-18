"""
content_based.py
================
Content-Based Filtering using movie genres.

We compute cosine similarity between TF-IDF genre vectors for every movie
and use the resulting similarity matrix to recommend movies similar to a
given title.

Classes:
    ContentBasedRecommender
        .fit(movies_df)                        - Build & store similarity matrix
        .recommend(movie_title, top_n=5)       - Return top-N similar movies
        .get_similarity_score(title_a, title_b)- Similarity between two titles
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessor import build_genre_matrix, clean_movies


class ContentBasedRecommender:
    """
    Content-Based Movie Recommender using TF-IDF genre vectors and
    cosine similarity.
    """

    def __init__(self) -> None:
        self.movies: pd.DataFrame = None          # cleaned movies DataFrame
        self.sim_matrix: np.ndarray = None        # (n_movies × n_movies) cosine sim
        self._title_to_idx: dict = {}             # movie title → row index
        self._idx_to_title: dict = {}             # row index → movie title
        self.is_fitted: bool = False

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        """
        Build the genre-based cosine similarity matrix.

        Args:
            movies (pd.DataFrame): Raw or cleaned movies DataFrame.

        Returns:
            self: Allows method chaining.
        """
        self.movies = clean_movies(movies)

        # Build TF-IDF feature matrix from genres
        genre_matrix, _ = build_genre_matrix(self.movies, method="tfidf")

        # Compute pairwise cosine similarity  →  (n_movies × n_movies)
        self.sim_matrix = cosine_similarity(genre_matrix)

        # Build title lookup maps (use cleaned title for UX, lowercase for matching)
        self._title_to_idx = {
            title.lower(): idx
            for idx, title in enumerate(self.movies["title"])
        }
        self._idx_to_title = {
            idx: title for title, idx in self._title_to_idx.items()
        }

        # Also map clean_title for easier look-ups
        for idx, row in self.movies.iterrows():
            key = row["clean_title"].lower()
            if key not in self._title_to_idx:
                self._title_to_idx[key] = idx

        self.is_fitted = True
        print(f"[ContentBased] Fitted on {len(self.movies)} movies.")
        return self

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(
        self,
        movie_title: str,
        top_n: int = 5,
        include_scores: bool = True,
    ) -> pd.DataFrame:
        """
        Recommend the top-N most similar movies to a given title.

        Args:
            movie_title  (str): Title of the seed movie.
            top_n        (int): Number of recommendations to return.
            include_scores (bool): Whether to include similarity scores.

        Returns:
            pd.DataFrame: Columns – title, genres, year, similarity_score
        """
        self._check_fitted()

        idx = self._resolve_index(movie_title)
        if idx is None:
            raise ValueError(
                f"Movie '{movie_title}' not found. "
                "Try checking the exact title from the dropdown."
            )

        # Get similarity scores for this movie against all others
        sim_scores = list(enumerate(self.sim_matrix[idx]))

        # Sort by similarity descending; exclude the query movie itself (idx)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [(i, s) for i, s in sim_scores if i != idx][:top_n]

        # Build result DataFrame
        indices = [i for i, _ in sim_scores]
        scores  = [s for _, s in sim_scores]

        result = self.movies.iloc[indices][["title", "genres", "year"]].copy()
        result.reset_index(drop=True, inplace=True)

        if include_scores:
            result["similarity_score"] = [round(s, 4) for s in scores]

        return result

    def get_similarity_score(self, title_a: str, title_b: str) -> float:
        """
        Return cosine similarity score between two movie titles.

        Args:
            title_a (str): First movie title.
            title_b (str): Second movie title.

        Returns:
            float: Similarity in [0, 1].
        """
        self._check_fitted()
        idx_a = self._resolve_index(title_a)
        idx_b = self._resolve_index(title_b)
        if idx_a is None or idx_b is None:
            raise ValueError("One or both movie titles not found.")
        return float(self.sim_matrix[idx_a, idx_b])

    def get_all_titles(self) -> list:
        """Return sorted list of all movie titles in the dataset."""
        self._check_fitted()
        return sorted(self.movies["title"].tolist())

    # ── Private helpers ────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Call .fit(movies_df) before making recommendations.")

    def _resolve_index(self, title: str) -> int | None:
        """
        Look up row index for a movie title (case-insensitive).
        Tries exact title, then clean_title, then partial match.
        """
        key = title.lower().strip()

        if key in self._title_to_idx:
            return self._title_to_idx[key]

        # Partial match fallback
        for stored_key, idx in self._title_to_idx.items():
            if key in stored_key or stored_key in key:
                return idx

        return None
