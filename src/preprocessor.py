"""
preprocessor.py
===============
Handles all data cleaning and feature engineering steps required before
feeding data into the recommendation algorithms.

Functions:
    clean_movies(df)            - Drops dupes, nulls; extracts year from title
    clean_ratings(df)           - Drops dupes, filters implausible values
    build_genre_matrix(df)      - One-hot / TF-IDF genre feature matrix
    build_user_item_matrix(df)  - Pivoted user × movie ratings sparse matrix
    normalize_ratings(df)       - Min-max normalize rating column
"""

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer


# ── Movie cleaning ─────────────────────────────────────────────────────────────

def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the movies DataFrame.

    Steps:
      - Drop duplicates on movieId
      - Drop rows where title or genres are null
      - Extract release year from title (e.g. "Toy Story (1995)")
      - Replace '(no genres listed)' with empty string

    Args:
        movies (pd.DataFrame): Raw movies DataFrame.

    Returns:
        pd.DataFrame: Cleaned movies DataFrame with added 'year' column.
    """
    df = movies.copy()

    # Remove duplicate movies
    df.drop_duplicates(subset=["movieId"], inplace=True)

    # Drop rows with critical nulls
    df.dropna(subset=["title", "genres"], inplace=True)

    # Extract year from title string like "Movie Name (YYYY)"
    df["year"] = df["title"].str.extract(r"\((\d{4})\)$").astype("float")

    # Clean the title (remove trailing year + parentheses)
    df["clean_title"] = df["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()

    # Normalise genres: replace '(no genres listed)' → empty string
    df["genres"] = df["genres"].str.replace("(no genres listed)", "", regex=False)

    df.reset_index(drop=True, inplace=True)
    return df


# ── Ratings cleaning ───────────────────────────────────────────────────────────

def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the ratings DataFrame.

    Steps:
      - Drop duplicates on (userId, movieId) — keep last rating
      - Drop rows with null userId, movieId, or rating
      - Filter ratings to valid range [0.5, 5.0]

    Args:
        ratings (pd.DataFrame): Raw ratings DataFrame.

    Returns:
        pd.DataFrame: Cleaned ratings DataFrame.
    """
    df = ratings.copy()

    # Keep the most recent rating if a user rated the same movie twice
    df.sort_values("timestamp", inplace=True)
    df.drop_duplicates(subset=["userId", "movieId"], keep="last", inplace=True)

    # Drop critical nulls
    df.dropna(subset=["userId", "movieId", "rating"], inplace=True)

    # Filter out implausible ratings (MovieLens scale: 0.5 – 5.0)
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]

    df.reset_index(drop=True, inplace=True)
    return df


# ── Genre feature matrix ───────────────────────────────────────────────────────

def build_genre_matrix(movies: pd.DataFrame, method: str = "tfidf") -> tuple:
    """
    Build a genre-based feature matrix for content-based filtering.

    Args:
        movies (pd.DataFrame): Cleaned movies DataFrame (must have 'genres' column).
        method (str): 'tfidf' (default) or 'onehot'.

    Returns:
        tuple(np.ndarray, list[str]):
            - Feature matrix of shape (n_movies, n_features)
            - List of feature names (genre labels)
    """
    # Replace pipe-separated genres with spaces so TF-IDF treats each as a token
    genre_strings = movies["genres"].str.replace("|", " ", regex=False)

    if method == "tfidf":
        vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
        matrix = vectorizer.fit_transform(genre_strings).toarray()
        feature_names = vectorizer.get_feature_names_out().tolist()
    else:
        # One-hot via get_dummies on exploded genres
        genre_dummies = genre_strings.str.get_dummies(sep=" ")
        matrix = genre_dummies.values.astype(float)
        feature_names = genre_dummies.columns.tolist()

    return matrix, feature_names


# ── User-item matrix ───────────────────────────────────────────────────────────

def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Build a user × movie pivot table of ratings.

    Unrated entries are NaN (sparse-friendly).

    Args:
        ratings (pd.DataFrame): Cleaned ratings DataFrame.

    Returns:
        pd.DataFrame: Shape (n_users, n_movies), indexed by userId, columns = movieId.
    """
    matrix = ratings.pivot_table(
        index="userId", columns="movieId", values="rating"
    )
    return matrix


# ── Rating normalisation ───────────────────────────────────────────────────────

def normalize_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Apply min-max normalization to the 'rating' column → [0, 1].

    Args:
        ratings (pd.DataFrame): Cleaned ratings DataFrame.

    Returns:
        pd.DataFrame: Same DataFrame with added 'rating_norm' column.
    """
    df = ratings.copy()
    scaler = MinMaxScaler(feature_range=(0, 1))
    df["rating_norm"] = scaler.fit_transform(df[["rating"]])
    return df
