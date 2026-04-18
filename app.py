"""
app.py  —  Movie Recommendation System · Streamlit UI
======================================================
Run with:   streamlit run app.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Dark background ── */
.stApp { background: #0d0f1a; color: #e2e8f0; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12152b 0%, #0d0f1a 100%);
    border-right: 1px solid #1e2340;
}
[data-testid="stSidebar"] * { color: #c8cfe8 !important; }

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1a1f3a 0%, #161929 100%);
    border: 1px solid #2a3060;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(99,102,241,0.25); }
.metric-label { font-size: 0.78rem; color: #818cf8; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
.metric-value { font-size: 1.9rem; font-weight: 700; color: #e0e7ff; margin-top: 4px; }
.metric-sub   { font-size: 0.72rem; color: #64748b; margin-top: 2px; }

/* ── Result table rows ── */
.rec-row {
    background: linear-gradient(90deg, #1a1f3a 0%, #161929 100%);
    border: 1px solid #2a3060;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin: 0.45rem 0;
    display: flex; align-items: center; gap: 1rem;
    transition: background 0.2s;
}
.rec-row:hover { background: linear-gradient(90deg, #232860 0%, #1a1f3a 100%); }
.rec-rank  { font-size: 1.4rem; font-weight: 700; color: #818cf8; min-width: 36px; }
.rec-title { font-size: 1rem; font-weight: 600; color: #e2e8f0; }
.rec-genre { font-size: 0.75rem; color: #64748b; margin-top: 2px; }
.rec-score { font-size: 0.9rem; font-weight: 600; color: #34d399; margin-left: auto; white-space: nowrap; }

/* ── Genre badges ── */
.genre-badge {
    display: inline-block;
    background: #1e264a;
    border: 1px solid #374080;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.7rem;
    color: #a5b4fc;
    margin: 2px 2px;
}

/* ── Section header ── */
.section-header {
    font-size: 1.35rem; font-weight: 700; color: #c7d2fe;
    border-left: 4px solid #6366f1;
    padding-left: 0.75rem; margin: 1.5rem 0 1rem 0;
}

/* ── Streamlit widgets overrides ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label { color: #a5b4fc !important; font-weight: 500; }

.stButton>button {
    background: linear-gradient(135deg, #6366f1, #818cf8);
    color: white; border: none; border-radius: 10px;
    padding: 0.6rem 2rem; font-weight: 600; font-size: 0.95rem;
    width: 100%; transition: all 0.2s;
}
.stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 14px rgba(99,102,241,0.5); }

/* ── Tabs ── */
button[data-baseweb="tab"] { color: #818cf8 !important; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: #e0e7ff !important;
    border-bottom-color: #6366f1 !important;
}

/* ── Divider ── */
hr { border-color: #1e2340; }
</style>
""", unsafe_allow_html=True)


# ── Model loading (cached) ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_recommender():
    """Load or train all models once, then cache them for the session."""
    sys.path.insert(0, os.path.dirname(__file__))
    from recommender import MovieRecommender
    rec = MovieRecommender()
    rec.load_or_train()
    return rec


# ── Colour palette for charts ──────────────────────────────────────────────────
PALETTE   = ["#6366f1", "#818cf8", "#a5b4fc", "#c7d2fe", "#4f46e5",
             "#7c3aed", "#8b5cf6", "#a78bfa", "#34d399", "#10b981"]
BG_COLOR  = "#0d0f1a"
AX_COLOR  = "#1a1f3a"
TEXT_CLR  = "#c8cfe8"
GRID_CLR  = "#1e2340"


def _apply_dark_style(fig, ax):
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(AX_COLOR)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.title.set_color(TEXT_CLR)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    ax.grid(color=GRID_CLR, linestyle="--", linewidth=0.5, alpha=0.7)


# ── Helper: render recommendation cards ───────────────────────────────────────

def _score_color(score: float) -> str:
    if score >= 0.75: return "#34d399"
    if score >= 0.50: return "#fbbf24"
    return "#f87171"


def render_rec_cards(df: pd.DataFrame, score_col: str) -> None:
    """Render styled recommendation cards from a DataFrame."""
    for _, row in df.iterrows():
        rank   = int(row.get("rank", _ + 1))
        title  = row.get("title", "—")
        genres = row.get("genres", "")
        score  = row.get(score_col, 0.0)
        avg_r  = row.get("avg_rating", None)
        yr     = row.get("year", "")
        yr_str = f"({int(yr)})" if pd.notna(yr) else ""

        genres_html = "".join(
            f'<span class="genre-badge">{g.strip()}</span>'
            for g in str(genres).split("|") if g.strip()
        )
        sc_color = _score_color(float(score))
        score_label = f"{score:.4f}"
        avg_str = f"⭐ {avg_r:.2f}" if avg_r and pd.notna(avg_r) else ""

        st.markdown(f"""
        <div class="rec-row">
            <div class="rec-rank">#{rank}</div>
            <div style="flex:1">
                <div class="rec-title">{title} <span style="color:#64748b;font-size:0.8rem">{yr_str}</span></div>
                <div style="margin-top:4px">{genres_html}</div>
            </div>
            <div style="text-align:right">
                <div style="color:{sc_color};font-weight:700;font-size:0.95rem">{score_label}</div>
                <div style="color:#64748b;font-size:0.75rem">{avg_str}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Loading spinner ────────────────────────────────────────────────────────
    with st.spinner("🚀  Initialising models (first run trains & caches — ~60 s) …"):
        rec = load_recommender()

    movies  = rec.get_movies()
    ratings = rec.get_ratings()
    avg_rat = rec.get_avg_ratings()

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎬 Movie Recommender")
        st.markdown("---")

        algorithm = st.selectbox(
            "Algorithm",
            ["Content-Based", "Collaborative Filtering", "Hybrid"],
            index=0,
        )

        st.markdown("---")
        st.markdown("**Select a Movie**")
        all_titles = rec.get_all_titles()
        movie_choice = st.selectbox(
            "Seed Movie",
            all_titles,
            index=all_titles.index("Toy Story (1995)") if "Toy Story (1995)" in all_titles else 0,
            label_visibility="collapsed",
        )

        user_id = None
        if algorithm in ("Collaborative Filtering", "Hybrid"):
            st.markdown("**User ID**")
            valid_ids = rec.get_valid_user_ids()
            user_id = st.number_input(
                "User ID",
                min_value=int(min(valid_ids)),
                max_value=int(max(valid_ids)),
                value=int(valid_ids[0]),
                step=1,
                label_visibility="collapsed",
            )

        alpha = 0.5
        if algorithm == "Hybrid":
            alpha = st.slider(
                "CF ↔ CB blend (alpha)",
                min_value=0.0, max_value=1.0, value=0.5, step=0.05,
                help="0 = pure Content-Based  |  1 = pure Collaborative",
            )

        top_n = st.slider("Top N recommendations", 3, 10, 5)

        st.markdown("---")
        run_btn = st.button("🔍  Get Recommendations", use_container_width=True)

    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem 0">
        <h1 style="font-size:2.6rem; font-weight:800;
            background: linear-gradient(135deg, #6366f1, #a5b4fc, #34d399);
            -webkit-background-clip:text; -webkit-text-fill-color:transparent">
            🎬 Movie Recommendation System
        </h1>
        <p style="color:#64748b; font-size:1rem; margin-top:-0.5rem">
            Content-Based · Collaborative Filtering · Hybrid  &nbsp;|&nbsp;
            Powered by MovieLens + SVD
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Dataset KPI cards ──────────────────────────────────────────────────────
    stats = rec.get_dataset_stats()
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, sub in [
        (c1, "🎬 Movies",   f"{stats['num_movies']:,}",   "in dataset"),
        (c2, "⭐ Ratings",  f"{stats['num_ratings']:,}",  "user interactions"),
        (c3, "👥 Users",    f"{stats['num_users']:,}",    "unique users"),
        (c4, "Avg Rating",  str(stats['avg_rating']),     f"out of 5.0"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{val}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main tabs ──────────────────────────────────────────────────────────────
    tab_recs, tab_viz, tab_eval = st.tabs(
        ["🎯  Recommendations", "📊  Visualisations", "📈  Model Evaluation"]
    )

    # ════════════════════════════════════════════════════
    # TAB 1 — Recommendations
    # ════════════════════════════════════════════════════
    with tab_recs:
        if run_btn:
            with st.spinner("Generating recommendations …"):
                try:
                    if algorithm == "Content-Based":
                        recs = rec.recommend_by_movie(movie_choice, top_n=top_n)
                        score_col = "similarity_score"
                        subtitle  = f"Movies similar to **{movie_choice}**"

                    elif algorithm == "Collaborative Filtering":
                        recs = rec.recommend_for_user(user_id=int(user_id), top_n=top_n)
                        score_col = "predicted_rating"
                        subtitle  = f"Top picks for **User {int(user_id)}**"

                    else:  # Hybrid
                        recs = rec.recommend_hybrid(
                            user_id=int(user_id),
                            movie_title=movie_choice,
                            top_n=top_n,
                            alpha=alpha,
                        )
                        score_col = "hybrid_score"
                        subtitle  = (
                            f"Hybrid recommendations for **User {int(user_id)}** "
                            f"based on **{movie_choice}** (α={alpha:.2f})"
                        )

                    st.markdown(
                        f'<div class="section-header">{subtitle}</div>',
                        unsafe_allow_html=True,
                    )
                    render_rec_cards(recs, score_col)

                    # ── Download button ────────────────────────────────────
                    st.markdown("<br>", unsafe_allow_html=True)
                    csv = recs.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️  Download as CSV",
                        data=csv,
                        file_name="recommendations.csv",
                        mime="text/csv",
                    )

                except ValueError as e:
                    st.error(f"⚠️  {e}")

        else:
            st.markdown("""
            <div style="text-align:center; padding: 4rem 2rem; color:#374060">
                <div style="font-size:4rem">🎬</div>
                <div style="font-size:1.1rem; margin-top:1rem">
                    Select a movie and algorithm in the sidebar,<br>
                    then click <b>Get Recommendations</b>.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════
    # TAB 2 — Visualisations
    # ════════════════════════════════════════════════════
    with tab_viz:
        col_left, col_right = st.columns(2)

        # ── 1. Rating distribution ──────────────────────────────────────────
        with col_left:
            st.markdown('<div class="section-header">Rating Distribution</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            rating_counts = ratings["rating"].value_counts().sort_index()
            bars = ax.bar(
                rating_counts.index.astype(str), rating_counts.values,
                color=PALETTE[:len(rating_counts)], edgecolor="#0d0f1a", linewidth=0.8
            )
            ax.set_xlabel("Rating")
            ax.set_ylabel("Count")
            ax.set_title("Distribution of Ratings")
            # Labels on bars
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 800,
                        f"{int(h):,}", ha="center", va="bottom",
                        color=TEXT_CLR, fontsize=7)
            _apply_dark_style(fig, ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── 2. Top 10 rated movies (average rating, min 50 reviews) ────────
        with col_right:
            st.markdown('<div class="section-header">Top 10 Highest-Rated Movies</div>', unsafe_allow_html=True)
            top_rated = (
                avg_rat[avg_rat["rating_count"] >= 50]
                .sort_values("avg_rating", ascending=False)
                .head(10)
                .merge(movies[["movieId", "title"]], on="movieId", how="left")
            )
            top_rated["short_title"] = top_rated["title"].str[:28] + "…"
            fig, ax = plt.subplots(figsize=(6, 3.8))
            bars = ax.barh(
                top_rated["short_title"][::-1], top_rated["avg_rating"][::-1],
                color=PALETTE[0], edgecolor="#0d0f1a"
            )
            ax.set_xlabel("Avg Rating")
            ax.set_xlim(3.5, 5.1)
            ax.set_title("Top Rated Movies (≥50 ratings)")
            for bar, val in zip(bars, top_rated["avg_rating"][::-1]):
                ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                        f"{val:.2f}", va="center", color=TEXT_CLR, fontsize=8)
            _apply_dark_style(fig, ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        col_left2, col_right2 = st.columns(2)

        # ── 3. Most popular movies (most ratings) ──────────────────────────
        with col_left2:
            st.markdown('<div class="section-header">Most Popular Movies</div>', unsafe_allow_html=True)
            popular = (
                avg_rat.sort_values("rating_count", ascending=False)
                .head(10)
                .merge(movies[["movieId", "title"]], on="movieId", how="left")
            )
            popular["short_title"] = popular["title"].str[:28] + "…"
            fig, ax = plt.subplots(figsize=(6, 3.8))
            cmap_vals = np.linspace(0.3, 1.0, len(popular))
            colors_p  = plt.cm.plasma(cmap_vals)
            ax.barh(
                popular["short_title"][::-1],
                popular["rating_count"][::-1],
                color=colors_p, edgecolor="#0d0f1a"
            )
            ax.set_xlabel("Number of Ratings")
            ax.set_title("Most Rated Movies")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            _apply_dark_style(fig, ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── 4. User activity graph ─────────────────────────────────────────
        with col_right2:
            st.markdown('<div class="section-header">User Activity (Top 20 Users)</div>', unsafe_allow_html=True)
            user_activity = (
                ratings.groupby("userId").size()
                .reset_index(name="num_ratings")
                .sort_values("num_ratings", ascending=False)
                .head(20)
            )
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.bar(
                user_activity["userId"].astype(str),
                user_activity["num_ratings"],
                color=PALETTE[8], edgecolor="#0d0f1a"
            )
            ax.set_xlabel("User ID")
            ax.set_ylabel("Ratings Given")
            ax.set_title("Most Active Users")
            plt.xticks(rotation=45, ha="right", fontsize=7)
            _apply_dark_style(fig, ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── 5. Genre frequency heatmap-style bar ───────────────────────────
        st.markdown('<div class="section-header">Genre Popularity</div>', unsafe_allow_html=True)
        genre_counts = (
            movies["genres"]
            .str.split("|")
            .explode()
            .value_counts()
            .drop(index="", errors="ignore")
            .head(15)
        )
        fig, ax = plt.subplots(figsize=(12, 3.5))
        genre_colors = plt.cm.cool(np.linspace(0.2, 0.9, len(genre_counts)))
        bars = ax.bar(
            genre_counts.index, genre_counts.values,
            color=genre_colors, edgecolor="#0d0f1a"
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+15, str(int(h)),
                    ha="center", va="bottom", color=TEXT_CLR, fontsize=8)
        ax.set_ylabel("Number of Movies")
        ax.set_title("Movies per Genre")
        plt.xticks(rotation=30, ha="right")
        _apply_dark_style(fig, ax)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ════════════════════════════════════════════════════
    # TAB 3 — Model Evaluation
    # ════════════════════════════════════════════════════
    with tab_eval:
        st.markdown('<div class="section-header">Model Evaluation Metrics (SVD on 20% Hold-out)</div>', unsafe_allow_html=True)

        report = rec.evaluate()

        # Metric cards row
        m1, m2, m3, m4 = st.columns(4)
        for col, label, val, desc in [
            (m1, "RMSE",       f"{report['rmse']:.4f}",      "Lower is better"),
            (m2, "Precision@5",f"{report['precision']:.4f}", "Fraction of relevant in top-5"),
            (m3, "Recall@5",   f"{report['recall']:.4f}",    "Coverage of relevant items"),
            (m4, "F1@5",       f"{report['f1']:.4f}",        "Harmonic mean P & R"),
        ]:
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-sub">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Metric interpretation table
        st.markdown('<div class="section-header">Metric Interpretation</div>', unsafe_allow_html=True)
        interp = pd.DataFrame({
            "Metric":    ["RMSE", "Precision@5", "Recall@5", "F1@5"],
            "Value":     [report["rmse"], report["precision"], report["recall"], report["f1"]],
            "Meaning":   [
                "Average prediction error in rating units",
                "Proportion of recommended movies that are truly liked",
                "Fraction of liked movies that were surfaced",
                "Balance between Precision and Recall",
            ],
            "Threshold": ["< 1.0 is good", "> 0.4 is good", "> 0.4 is good", "> 0.4 is good"],
        })
        st.dataframe(
            interp.style.format({"Value": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        # Visual bar chart of metrics (excluding RMSE, different scale)
        st.markdown('<div class="section-header">P / R / F1 Visual</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7, 3))
        labels = ["Precision@5", "Recall@5", "F1@5"]
        vals   = [report["precision"], report["recall"], report["f1"]]
        bars   = ax.bar(labels, vals, color=[PALETTE[0], PALETTE[8], PALETTE[4]],
                        edgecolor="#0d0f1a", width=0.4)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.set_title("Precision, Recall & F1 @ K=5")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.015,
                    f"{v:.4f}", ha="center", va="bottom", color=TEXT_CLR, fontsize=9, fontweight="bold")
        _apply_dark_style(fig, ax)
        col_c, _ = st.columns([1, 1])
        with col_c:
            st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("<br>", unsafe_allow_html=True)
        st.info(
            "**Evaluation setup:** SVD model trained on 80% of ratings, "
            "evaluated on the remaining 20% hold-out set. Relevance threshold = 3.5 stars."
        )


if __name__ == "__main__":
    main()
