"""
evaluator.py
============
Model evaluation module.

Implements:
    - RMSE  (Root Mean Squared Error)      — accuracy of rating predictions
    - Precision@K                          — fraction of top-K that are relevant
    - Recall@K                             — fraction of relevant items in top-K
    - F1@K                                 — harmonic mean of Precision and Recall

These metrics cover both accuracy (RMSE) and ranking quality (P/R/F1).
"""

import numpy as np
import pandas as pd
from collections import defaultdict

from surprise import accuracy
from surprise.model_selection import train_test_split
from surprise import Dataset, Reader


# ── RMSE ───────────────────────────────────────────────────────────────────────

def compute_rmse(predictions: list) -> float:
    """
    Compute RMSE from a list of Surprise `Prediction` namedtuples.

    Args:
        predictions (list): Output of algo.test(testset).

    Returns:
        float: RMSE value.
    """
    rmse = accuracy.rmse(predictions, verbose=False)
    print(f"[Evaluator] RMSE: {rmse:.4f}")
    return round(float(rmse), 4)


# ── Precision / Recall / F1 at K ──────────────────────────────────────────────

def precision_recall_at_k(
    predictions: list,
    k: int = 5,
    threshold: float = 3.5,
) -> dict:
    """
    Compute mean Precision@K, Recall@K and F1@K across all users.

    A prediction is considered "relevant" if the *true* rating >= threshold.
    A prediction is considered "recommended" if it appears in the user's top-K
    predictions sorted by estimated rating.

    Args:
        predictions (list): Surprise Prediction namedtuples (from algo.test).
        k           (int):  Cut-off rank.
        threshold  (float): Minimum rating to consider an item relevant.

    Returns:
        dict: {precision, recall, f1, k, threshold}
    """
    # Group predictions by user
    user_preds = defaultdict(list)
    for pred in predictions:
        user_preds[pred.uid].append(pred)

    precisions, recalls, f1s = [], [], []

    for uid, preds in user_preds.items():
        # Sort by estimated rating (descending) → top-K recommended
        preds_sorted = sorted(preds, key=lambda p: p.est, reverse=True)
        top_k = preds_sorted[:k]

        # Count relevant items in top-K
        n_rel_and_rec = sum(1 for p in top_k if p.r_ui >= threshold)

        # Total relevant items for this user (in the full prediction list)
        n_rel = sum(1 for p in preds if p.r_ui >= threshold)

        precision = n_rel_and_rec / k          if k          else 0.0
        recall    = n_rel_and_rec / n_rel      if n_rel      else 0.0
        f1        = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    mean_precision = round(float(np.mean(precisions)), 4) if precisions else 0.0
    mean_recall    = round(float(np.mean(recalls)),    4) if recalls    else 0.0
    mean_f1        = round(float(np.mean(f1s)),        4) if f1s        else 0.0

    metrics = {
        "precision": mean_precision,
        "recall":    mean_recall,
        "f1":        mean_f1,
        "k":         k,
        "threshold": threshold,
    }

    print(
        f"[Evaluator] @K={k}  Precision={mean_precision:.4f} "
        f"Recall={mean_recall:.4f}  F1={mean_f1:.4f}"
    )
    return metrics


# ── Full evaluation report ─────────────────────────────────────────────────────

def full_evaluation_report(
    predictions: list,
    k: int = 5,
    threshold: float = 3.5,
) -> dict:
    """
    Run all evaluation metrics and return a combined report.

    Args:
        predictions (list): Surprise Prediction namedtuples.
        k           (int):  Precision/Recall cut-off.
        threshold  (float): Relevance threshold.

    Returns:
        dict: {rmse, precision, recall, f1, k, threshold}
    """
    rmse    = compute_rmse(predictions)
    pr_dict = precision_recall_at_k(predictions, k=k, threshold=threshold)

    report = {"rmse": rmse, **pr_dict}
    return report
