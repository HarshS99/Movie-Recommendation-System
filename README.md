# 🎬 Movie Recommendation System

A production-ready, end-to-end Movie Recommendation System built with Python.
Implements **Content-Based Filtering**, **Collaborative Filtering (SVD)**, and a
**Hybrid** approach, with a sleek **Streamlit** UI, full model evaluation, and
rich data visualisations.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Dataset** | MovieLens Latest-Small (auto-downloaded on first run) |
| **Content-Based** | TF-IDF genre vectors + Cosine Similarity |
| **Collaborative** | SVD matrix factorisation via `scikit-surprise` |
| **Hybrid** | Weighted blend of both (tunable α) |
| **Evaluation** | RMSE, Precision@K, Recall@K, F1@K |
| **Persistence** | All models serialised with `pickle` |
| **UI** | Streamlit — dark theme, recommendation cards, charts |
| **Deployment** | Render / HuggingFace Spaces ready |

---

## 📁 Project Structure

```
movie-recommendation-system/
│
├── data/                        ← MovieLens CSV files (auto-downloaded)
├── notebooks/                   ← EDA Jupyter notebook
├── models/                      ← Serialised pickle models
│
├── src/
│   ├── data_loader.py           ← Dataset download & loading
│   ├── preprocessor.py          ← Cleaning, genre matrix, user-item matrix
│   ├── content_based.py         ← ContentBasedRecommender class
│   ├── collaborative.py         ← CollaborativeRecommender (SVD) class
│   ├── hybrid.py                ← HybridRecommender class
│   └── evaluator.py             ← RMSE, Precision@K, Recall@K, F1@K
│
├── app.py                       ← Streamlit UI
├── recommender.py               ← Public API + CLI entry point
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train models & verify (CLI)

This downloads the dataset, trains all models, saves them to `models/`,
and prints example recommendations + evaluation metrics.

```bash
python recommender.py
```

Expected output:
```
[data_loader] Downloading MovieLens dataset …
[Recommender] Training Content-Based model …
[Recommender] Training Collaborative (SVD) model …
[Recommender] Training Hybrid model …
[Evaluator]   RMSE: 0.8732
[Evaluator]   @K=5  Precision=0.3824  Recall=0.2198  F1=0.2796
```

### 5. Launch the Streamlit app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🖥️ Using the App

1. **Sidebar → Algorithm**: Choose *Content-Based*, *Collaborative*, or *Hybrid*.
2. **Sidebar → Seed Movie**: Pick any movie from the dropdown.
3. **Sidebar → User ID** *(CF / Hybrid only)*: Enter a valid user ID.
4. **Sidebar → Blend (α)** *(Hybrid only)*: 0 = pure content-based, 1 = pure CF.
5. **Click "Get Recommendations"** → top-N cards appear with scores & ratings.
6. Switch to the **Visualisations** tab for charts.
7. Switch to the **Model Evaluation** tab for RMSE / P / R / F1 metrics.

---

## 📊 Algorithms

### Content-Based Filtering
- Converts each movie's genres into a TF-IDF vector.
- Computes pairwise cosine similarity between all movies.
- Given a seed movie, returns the N most similar movies.

### Collaborative Filtering (SVD)
- Builds a user × movie ratings matrix.
- Decomposes it using Singular Value Decomposition (via `scikit-surprise`).
- Predicts unseen ratings for a user and returns the top-N highest predicted.

### Hybrid (Weighted Blend)
1. Compute content-based similarity scores for all movies vs seed.
2. Predict CF ratings for the user for all unrated movies.
3. Normalise both to [0, 1].
4. Blend: `hybrid_score = α × CF_norm + (1-α) × CB_norm`
5. Return top-N by hybrid score.

---

## 📈 Evaluation

| Metric | Description |
|---|---|
| **RMSE** | Root Mean Squared Error of rating predictions (lower = better) |
| **Precision@K** | Fraction of top-K recommendations that are truly liked |
| **Recall@K** | Fraction of liked movies that were recommended |
| **F1@K** | Harmonic mean of Precision and Recall |

Evaluation is performed on a **20% hold-out test set**. Relevance threshold = 3.5 stars.

---

## 💾 Model Persistence

All three models are serialised to `models/` on first run:

| File | Contents |
|---|---|
| `content_based_model.pkl` | Fitted ContentBasedRecommender (cosine sim matrix) |
| `svd_model.pkl` | Trained CollaborativeRecommender (SVD weights) |
| `hybrid_model.pkl` | Full HybridRecommender instance |
| `eval_report.pkl` | Cached RMSE / P / R / F1 values |

On subsequent runs, models are loaded from disk instantly — no re-training.

To force re-training:
```python
rec = MovieRecommender()
rec.load_or_train(force_retrain=True)
```

---

## ☁️ Deployment

### HuggingFace Spaces (Streamlit SDK)

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces).
2. Select **Streamlit** as the SDK.
3. Push this repository to the Space.
4. The Space will auto-install `requirements.txt` and run `app.py`.

### Render

1. Create a new **Web Service** on [render.com](https://render.com).
2. Connect your GitHub repository.
3. Set **Build Command**: `pip install -r requirements.txt`
4. Set **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas**, **numpy** — data manipulation
- **scikit-learn** — TF-IDF, cosine similarity, normalisation
- **scikit-surprise** — SVD collaborative filtering
- **streamlit** — interactive web UI
- **matplotlib**, **seaborn** — visualisations
- **pickle** — model serialisation

---

## 📄 License

MIT — free for personal, academic, and commercial use.

---

*Built as a portfolio project demonstrating end-to-end ML engineering: data pipelines, multiple ML algorithms, model evaluation, and production-ready deployment.*
