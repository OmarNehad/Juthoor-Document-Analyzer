import nltk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

# Ensure required NLTK data is available
for resource, path in [('punkt', 'tokenizers/punkt'), ('stopwords', 'corpora/stopwords'), ('punkt_tab', 'tokenizers/punkt_tab')]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource)

LANGUAGE = "english"

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _num_sentences(sentences: list, compression_ratio: float) -> int:
    return max(1, int(len(sentences) * compression_ratio))


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _style_fig(fig, ax, title: str):
    """Apply consistent dark styling to all charts."""
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")
    ax.set_title(title, color="#e0e0e0", fontsize=13, pad=14, fontweight="bold")
    ax.tick_params(colors="#9a9a9a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2e2e3e")
    ax.xaxis.label.set_color("#9a9a9a")
    ax.yaxis.label.set_color("#9a9a9a")


# ─────────────────────────────────────────────
# METHOD 1 — BASIC (first-N sentences)
# ─────────────────────────────────────────────

def _summarize_basic(sentences: list, n: int):
    scores = [1.0] * len(sentences)          # all sentences score equally
    selected_idx = list(range(n))
    summary = " ".join(sentences[:n])
    return summary, scores, selected_idx


def _visualize_basic(sentences: list, scores: list, selected_idx: list) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.5))
    colors = ["#4a9eff" if i in selected_idx else "#2e2e3e" for i in range(len(scores))]
    ax.bar(range(len(scores)), scores, color=colors, edgecolor="none")
    ax.set_xlabel("Sentence index")
    ax.set_ylabel("Score")
    _style_fig(fig, ax, "Basic — Uniform Sentence Scores (first N selected)")
    ax.set_ylim(0, 1.4)
    ax.axhline(1.0, color="#ff6b6b", linewidth=1, linestyle="--", alpha=0.6)
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# METHOD 2 — TF-IDF
# ─────────────────────────────────────────────

def _summarize_tfidf(sentences: list, n: int):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Score each sentence = sum of its TF-IDF values
    sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
    # Normalize by sentence length to avoid bias toward long sentences
    lengths = np.array([len(s.split()) for s in sentences], dtype=float)
    lengths[lengths == 0] = 1
    sentence_scores = sentence_scores / lengths

    top_idx = sorted(np.argsort(sentence_scores)[-n:])
    summary = " ".join([sentences[i] for i in top_idx])

    # Top word scores for visualization
    feature_names = vectorizer.get_feature_names_out()
    word_scores = np.array(tfidf_matrix.sum(axis=0)).flatten()
    top_word_idx = np.argsort(word_scores)[-15:]
    top_words = [(feature_names[i], word_scores[i]) for i in top_word_idx]

    return summary, sentence_scores, top_idx, top_words


def _visualize_tfidf(sentences, sentence_scores, selected_idx, top_words) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    # Left: sentence scores
    colors = ["#4a9eff" if i in selected_idx else "#2e2e3e" for i in range(len(sentence_scores))]
    ax1.bar(range(len(sentence_scores)), sentence_scores, color=colors, edgecolor="none")
    _style_fig(fig, ax1, "TF-IDF — Sentence Scores (blue = selected)")
    ax1.set_xlabel("Sentence index")
    ax1.set_ylabel("Normalized TF-IDF score")

    # Right: top word scores
    words, wscores = zip(*top_words)
    ax2.barh(words, wscores, color="#a78bfa", edgecolor="none")
    _style_fig(fig, ax2, "TF-IDF — Top 15 Word Scores")
    ax2.set_xlabel("Cumulative TF-IDF")

    fig.tight_layout(pad=2)
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# METHOD 3 — TEXTRANK
# ─────────────────────────────────────────────

def _summarize_textrank(text: str, sentences: list, n: int):
    parser = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
    stemmer = Stemmer(LANGUAGE)
    summarizer = TextRankSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANGUAGE)

    result = summarizer(parser.document, n)
    selected_sentences = [str(s) for s in result]
    summary = " ".join(selected_sentences)

    # Build similarity matrix for visualization
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences[:40])  # cap at 40 for performance
        sim_matrix = cosine_similarity(tfidf_matrix)
    except Exception:
        sim_matrix = np.zeros((len(sentences[:40]), len(sentences[:40])))

    selected_idx = [i for i, s in enumerate(sentences) if s in selected_sentences]
    return summary, sim_matrix, selected_idx


def _visualize_textrank(sim_matrix, selected_idx) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim_matrix, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")

    # Highlight selected sentences
    for idx in selected_idx:
        if idx < sim_matrix.shape[0]:
            ax.axhline(idx, color="#ff6b6b", linewidth=1.2, alpha=0.8)
            ax.axvline(idx, color="#ff6b6b", linewidth=1.2, alpha=0.8)

    _style_fig(fig, ax, "TextRank — Sentence Similarity Matrix\n(red lines = selected sentences)")
    ax.set_xlabel("Sentence index")
    ax.set_ylabel("Sentence index")
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# METHOD 4 — LEXRANK
# ─────────────────────────────────────────────

def _summarize_lexrank(text: str, sentences: list, n: int, threshold: float = 0.1):
    parser = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
    stemmer = Stemmer(LANGUAGE)
    summarizer = LexRankSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANGUAGE)

    result = summarizer(parser.document, n)
    selected_sentences = [str(s) for s in result]
    summary = " ".join(selected_sentences)

    # Similarity matrix with threshold applied
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences[:40])
        sim_matrix = cosine_similarity(tfidf_matrix)
        thresholded = np.where(sim_matrix >= threshold, sim_matrix, 0)
    except Exception:
        sim_matrix = np.zeros((len(sentences[:40]), len(sentences[:40])))
        thresholded = sim_matrix

    selected_idx = [i for i, s in enumerate(sentences) if s in selected_sentences]
    return summary, thresholded, selected_idx, threshold


def _visualize_lexrank(sim_matrix, selected_idx, threshold) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: thresholded matrix
    im = ax1.imshow(sim_matrix, cmap="Purples", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax1, label="Similarity (below threshold = 0)")
    for idx in selected_idx:
        if idx < sim_matrix.shape[0]:
            ax1.axhline(idx, color="#ff6b6b", linewidth=1.2, alpha=0.8)
            ax1.axvline(idx, color="#ff6b6b", linewidth=1.2, alpha=0.8)
    _style_fig(fig, ax1, f"LexRank — Thresholded Matrix (t={threshold})\n(red = selected)")
    ax1.set_xlabel("Sentence index")
    ax1.set_ylabel("Sentence index")

    # Right: edge count per sentence (degree centrality)
    degrees = (sim_matrix > 0).sum(axis=1)
    colors = ["#a78bfa" if i in selected_idx else "#2e2e3e" for i in range(len(degrees))]
    ax2.bar(range(len(degrees)), degrees, color=colors, edgecolor="none")
    _style_fig(fig, ax2, "LexRank — Degree Centrality\n(connections above threshold)")
    ax2.set_xlabel("Sentence index")
    ax2.set_ylabel("# of connections")

    fig.tight_layout(pad=2)
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# METHOD 5 — LSA
# ─────────────────────────────────────────────

def _summarize_lsa(text: str, sentences: list, n: int):
    parser = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
    stemmer = Stemmer(LANGUAGE)
    summarizer = LsaSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANGUAGE)

    result = summarizer(parser.document, n)
    selected_sentences = [str(s) for s in result]
    summary = " ".join(selected_sentences)

    # SVD on TF-IDF matrix for visualization
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences).toarray()
        U, sigma, Vt = np.linalg.svd(tfidf_matrix, full_matrices=False)
    except Exception:
        sigma = np.zeros(10)
        Vt = np.zeros((10, len(sentences)))

    selected_idx = [i for i, s in enumerate(sentences) if s in selected_sentences]
    return summary, sigma, Vt, selected_idx


def _visualize_lsa(sigma, Vt, selected_idx) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    # Left: singular values = topic importance
    top_k = min(15, len(sigma))
    ax1.bar(range(top_k), sigma[:top_k], color="#34d399", edgecolor="none")
    _style_fig(fig, ax1, "LSA — Singular Values (Topic Importance)")
    ax1.set_xlabel("Topic index")
    ax1.set_ylabel("Singular value")

    # Right: sentence scores in top-2 topic space
    if Vt.shape[0] >= 2 and len(selected_idx) > 0:
        ax2.scatter(Vt[0], Vt[1], color="#2e2e3e", s=30, zorder=2, label="Sentences")
        sel = [i for i in selected_idx if i < Vt.shape[1]]
        if sel:
            ax2.scatter(Vt[0, sel], Vt[1, sel], color="#f59e0b", s=80,
                        zorder=3, label="Selected", edgecolors="#fff", linewidths=0.5)
        _style_fig(fig, ax2, "LSA — Sentences in Topic Space\n(Topic 1 vs Topic 2)")
        ax2.set_xlabel("Topic 1")
        ax2.set_ylabel("Topic 2")
        ax2.legend(labelcolor="#9a9a9a", facecolor="#1a1d27", edgecolor="#2e2e3e")
    else:
        ax2.text(0.5, 0.5, "Not enough topics\nto plot 2D space",
                 ha="center", va="center", color="#9a9a9a", transform=ax2.transAxes)
        _style_fig(fig, ax2, "LSA — Topic Space")

    fig.tight_layout(pad=2)
    return _fig_to_bytes(fig)


# ─────────────────────────────────────────────
# PUBLIC API — called from app.py
# ─────────────────────────────────────────────

def summarize_text(text: str, compression_ratio: float = 0.3, method: str = "tfidf"):
    """
    Summarize text using the chosen method.

    Returns:
        summary (str)
        visualization (bytes) — PNG image
        method_label (str)
        stats (dict) — extra info for display
    """
    if not text or not text.strip():
        return "", None, method, {}

    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return text, None, method, {}

    n = _num_sentences(sentences, compression_ratio)
    stats = {"total_sentences": len(sentences), "selected_sentences": n}

    if method == "basic":
        summary, scores, selected_idx = _summarize_basic(sentences, n)
        viz = _visualize_basic(sentences, scores, selected_idx)

    elif method == "tfidf":
        summary, sentence_scores, selected_idx, top_words = _summarize_tfidf(sentences, n)
        viz = _visualize_tfidf(sentences, sentence_scores, selected_idx, top_words)

    elif method == "textrank":
        summary, sim_matrix, selected_idx = _summarize_textrank(text, sentences, n)
        viz = _visualize_textrank(sim_matrix, selected_idx)

    elif method == "lexrank":
        summary, sim_matrix, selected_idx, threshold = _summarize_lexrank(text, sentences, n)
        viz = _visualize_lexrank(sim_matrix, selected_idx, threshold)

    elif method == "lsa":
        summary, sigma, Vt, selected_idx = _summarize_lsa(text, sentences, n)
        viz = _visualize_lsa(sigma, Vt, selected_idx)

    else:
        raise ValueError(f"Unknown method: {method}")

    stats["selected_idx"] = selected_idx
    return summary, viz, method, stats