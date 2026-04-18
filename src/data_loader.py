"""
data_loader.py
==============
Handles automatic downloading, caching, and loading of the MovieLens
latest-small dataset from GroupLens. Also provides summary statistics.

Functions:
    download_movielens()    - Downloads and unzips dataset into data/
    load_movies()           - Returns movies DataFrame
    load_ratings()          - Returns ratings DataFrame
    summary_stats()         - Prints exploratory statistics to stdout
"""

import os
import io
import zipfile
import requests
import pandas as pd
import numpy as np

# ── Constants ──────────────────────────────────────────────────────────────────
MOVIELENS_URL   = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR        = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
MOVIES_PATH     = os.path.join(DATA_DIR, "movies.csv")
RATINGS_PATH    = os.path.join(DATA_DIR, "ratings.csv")
LINKS_PATH      = os.path.join(DATA_DIR, "links.csv")
TAGS_PATH       = os.path.join(DATA_DIR, "tags.csv")


# ── Public API ─────────────────────────────────────────────────────────────────

def download_movielens(force: bool = False) -> None:
    """
    Download and extract the MovieLens latest-small dataset.

    Args:
        force (bool): Re-download even if files already exist.
    """
    if not force and os.path.exists(MOVIES_PATH) and os.path.exists(RATINGS_PATH):
        print("[data_loader] Dataset already present — skipping download.")
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[data_loader] Downloading MovieLens dataset from:\n  {MOVIELENS_URL}")

    response = requests.get(MOVIELENS_URL, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    downloaded = 0
    chunks = []

    for chunk in response.iter_content(chunk_size=8192):
        chunks.append(chunk)
        downloaded += len(chunk)
        if total:
            pct = downloaded / total * 100
            print(f"\r  Progress: {pct:.1f}%", end="", flush=True)

    print("\n[data_loader] Extracting archive …")
    zip_bytes = b"".join(chunks)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            # Flatten: strip the top-level folder from the zip paths
            filename = os.path.basename(member)
            if filename in ("movies.csv", "ratings.csv", "links.csv", "tags.csv"):
                target = os.path.join(DATA_DIR, filename)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                print(f"  Extracted: {filename}")

    print("[data_loader] Download complete.")


def load_movies() -> pd.DataFrame:
    """
    Load the movies.csv file.

    Returns:
        pd.DataFrame with columns: movieId, title, genres
    """
    _ensure_dataset()
    df = pd.read_csv(MOVIES_PATH)
    return df


def load_ratings() -> pd.DataFrame:
    """
    Load the ratings.csv file.

    Returns:
        pd.DataFrame with columns: userId, movieId, rating, timestamp
    """
    _ensure_dataset()
    df = pd.read_csv(RATINGS_PATH)
    return df


def load_all() -> dict:
    """
    Convenience loader — returns all four DataFrames as a dict.

    Returns:
        dict with keys: 'movies', 'ratings', 'links', 'tags'
    """
    _ensure_dataset()
    data = {
        "movies":  pd.read_csv(MOVIES_PATH),
        "ratings": pd.read_csv(RATINGS_PATH),
    }
    if os.path.exists(LINKS_PATH):
        data["links"] = pd.read_csv(LINKS_PATH)
    if os.path.exists(TAGS_PATH):
        data["tags"] = pd.read_csv(TAGS_PATH)
    return data


def summary_stats(movies: pd.DataFrame = None, ratings: pd.DataFrame = None) -> dict:
    """
    Print and return summary statistics for the dataset.

    Args:
        movies  (pd.DataFrame): Optional pre-loaded movies DataFrame.
        ratings (pd.DataFrame): Optional pre-loaded ratings DataFrame.

    Returns:
        dict with summary metrics.
    """
    if movies is None:
        movies = load_movies()
    if ratings is None:
        ratings = load_ratings()

    stats = {
        "num_movies":     len(movies),
        "num_ratings":    len(ratings),
        "num_users":      ratings["userId"].nunique(),
        "rating_scale":   (ratings["rating"].min(), ratings["rating"].max()),
        "avg_rating":     round(ratings["rating"].mean(), 4),
        "ratings_per_user_median": round(ratings.groupby("userId").size().median(), 1),
        "ratings_per_movie_median": round(ratings.groupby("movieId").size().median(), 1),
        "sparsity_pct":   round(
            (1 - len(ratings) / (ratings["userId"].nunique() * movies["movieId"].nunique())) * 100,
            2,
        ),
        "missing_movies":  movies.isnull().sum().to_dict(),
        "missing_ratings": ratings.isnull().sum().to_dict(),
    }

    print("=" * 55)
    print("  MovieLens Dataset Summary")
    print("=" * 55)
    print(f"  Movies          : {stats['num_movies']:,}")
    print(f"  Ratings         : {stats['num_ratings']:,}")
    print(f"  Users           : {stats['num_users']:,}")
    print(f"  Rating range    : {stats['rating_scale'][0]} – {stats['rating_scale'][1]}")
    print(f"  Avg rating      : {stats['avg_rating']}")
    print(f"  Matrix sparsity : {stats['sparsity_pct']}%")
    print(f"  Missing (movies): {stats['missing_movies']}")
    print("=" * 55)

    return stats


# ── Private helpers ────────────────────────────────────────────────────────────

def _ensure_dataset() -> None:
    """Download the dataset if the expected files are missing."""
    if not (os.path.exists(MOVIES_PATH) and os.path.exists(RATINGS_PATH)):
        download_movielens()
