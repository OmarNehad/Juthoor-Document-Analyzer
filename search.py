import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────

_embedding_model = None  # lazy-loaded once

def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _style_fig(fig, ax, title: str):
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")
    ax.set_title(title, color="#e0e0e0", fontsize=12, pad=12, fontweight="bold")
    ax.tick_params(colors="#9a9a9a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2e2e3e")
    ax.xaxis.label.set_color("#9a9a9a")
    ax.yaxis.label.set_color("#9a9a9a")


# ─────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────

def _visualize_tfidf(query: str, pages: list, scores: list, top_k_idx: list) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    # Left: similarity scores per page
    colors = ["#4a9eff" if i in top_k_idx else "#2e2e3e" for i in range(len(scores))]
    ax1.bar([f"p{p['page']+1}" for p in pages], scores, color=colors, edgecolor="none")
    _style_fig(fig, ax1, "TF-IDF — Query Similarity per Page\n(blue = returned results)")
    ax1.set_xlabel("Page")
    ax1.set_ylabel("Cosine similarity")
    ax1.tick_params(axis='x', rotation=45)

    # Right: top matching terms between query and top result
    if top_k_idx:
        vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [p["text"] for p in pages]
        try:
            tfidf_matrix = vectorizer.fit_transform(corpus + [query])
            feature_names = vectorizer.get_feature_names_out()
            query_vec = tfidf_matrix[-1].toarray().flatten()
            top_term_idx = np.argsort(query_vec)[-12:]
            terms = [feature_names[i] for i in top_term_idx]
            term_scores = [query_vec[i] for i in top_term_idx]
            ax2.barh(terms, term_scores, color="#a78bfa", edgecolor="none")
            _style_fig(fig, ax2, "TF-IDF — Top Query Term Weights")
            ax2.set_xlabel("TF-IDF weight")
        except Exception:
            ax2.text(0.5, 0.5, "Could not compute term weights",
                     ha="center", va="center", color="#9a9a9a", transform=ax2.transAxes)
            _style_fig(fig, ax2, "TF-IDF — Term Weights")

    fig.tight_layout(pad=2)
    return _fig_to_bytes(fig)


def _visualize_embeddings(query: str, pages: list, scores: list,
                           top_k_idx: list, embeddings: np.ndarray,
                           query_embedding: np.ndarray) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    # Left: similarity scores per page
    colors = ["#34d399" if i in top_k_idx else "#2e2e3e" for i in range(len(scores))]
    ax1.bar([f"p{p['page']+1}" for p in pages], scores, color=colors, edgecolor="none")
    _style_fig(fig, ax1, "Embeddings — Query Similarity per Page\n(green = returned results)")
    ax1.set_xlabel("Page")
    ax1.set_ylabel("Cosine similarity")
    ax1.tick_params(axis='x', rotation=45)

    # Right: 2D PCA projection of embeddings + query
    try:
        from sklearn.decomposition import PCA
        all_vecs = np.vstack([embeddings, query_embedding.reshape(1, -1)])
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(all_vecs)

        page_pts = reduced[:-1]
        query_pt = reduced[-1]

        # Plot all pages
        ax2.scatter(page_pts[:, 0], page_pts[:, 1],
                    color="#2e3a4e", s=40, zorder=2, label="Pages")

        # Highlight top results
        top_pts = page_pts[top_k_idx]
        ax2.scatter(top_pts[:, 0], top_pts[:, 1],
                    color="#34d399", s=80, zorder=3,
                    label="Results", edgecolors="#fff", linewidths=0.5)

        # Plot query
        ax2.scatter(query_pt[0], query_pt[1],
                    color="#f59e0b", s=120, zorder=4,
                    marker="*", label="Query", edgecolors="#fff", linewidths=0.5)

        # Draw lines from query to top results
        for pt in top_pts:
            ax2.plot([query_pt[0], pt[0]], [query_pt[1], pt[1]],
                     color="#34d399", linewidth=0.8, alpha=0.5, zorder=1)

        _style_fig(fig, ax2, "Embeddings — 2D PCA Projection\n(★ = query, green = results)")
        ax2.set_xlabel("PCA dimension 1")
        ax2.set_ylabel("PCA dimension 2")
        ax2.legend(labelcolor="#9a9a9a", facecolor="#1a1d27", edgecolor="#2e2e3e", fontsize=8)

    except Exception:
        ax2.text(0.5, 0.5, "Could not project embeddings to 2D",
                 ha="center", va="center", color="#9a9a9a", transform=ax2.transAxes)
        _style_fig(fig, ax2, "Embeddings — 2D Projection")

    fig.tight_layout(pad=2)
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# SEARCH METHODS
# ─────────────────────────────────────────────

def _search_tfidf(query: str, pages: list, top_k: int, threshold: float):
    corpus = [p["text"] for p in pages]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [query])

    page_vecs = tfidf_matrix[:-1]
    query_vec = tfidf_matrix[-1]

    scores = cosine_similarity(query_vec, page_vecs).flatten()

    top_k_idx = [
        i for i in np.argsort(scores)[::-1]
        if scores[i] >= threshold
    ][:top_k]

    results = [
        {
            "page": pages[i]["page"],
            "text": pages[i]["text"],
            "similarity": round(float(scores[i]) * 100, 1),
        }
        for i in top_k_idx
    ]

    viz = _visualize_tfidf(query, pages, scores, top_k_idx)
    return results, viz


def _search_embeddings(query: str, pages: list, top_k: int, threshold: float):
    model = _get_embedding_model()
    corpus = [p["text"] for p in pages]

    embeddings = model.encode(corpus, convert_to_numpy=True, show_progress_bar=False)
    query_embedding = model.encode([query], convert_to_numpy=True, show_progress_bar=False)

    scores = cosine_similarity(query_embedding, embeddings).flatten()

    top_k_idx = [
        i for i in np.argsort(scores)[::-1]
        if scores[i] >= threshold
    ][:top_k]

    results = [
        {
            "page": pages[i]["page"],
            "text": pages[i]["text"],
            "similarity": round(float(scores[i]) * 100, 1),
        }
        for i in top_k_idx
    ]

    viz = _visualize_embeddings(query, pages, scores, top_k_idx, embeddings, query_embedding)
    return results, viz


# ─────────────────────────────────────────────
# PUBLIC API — called from app.py
# ─────────────────────────────────────────────

def semantic_search(
    query: str,
    extracted_spans: list,
    top_k: int = 5,
    similarity_threshold: float = 0.1,
    method: str = "embeddings",
) -> tuple:
    """
    Search the document for the most relevant pages.

    Args:
        query:                User search query
        extracted_spans:      Raw spans from extractor
        top_k:                Max number of results to return
        similarity_threshold: Minimum similarity score (0–1)
        method:               'tfidf' or 'embeddings'

    Returns:
        results (list of dicts), visualization (bytes)
    """
    from extractor import extract_text_by_page
    pages = extract_text_by_page(extracted_spans)

    if not pages or not query.strip():
        return [], None

    if method == "tfidf":
        return _search_tfidf(query, pages, top_k, similarity_threshold)
    elif method == "embeddings":
        return _search_embeddings(query, pages, top_k, similarity_threshold)
    else:
        raise ValueError(f"Unknown method: {method}")