"""
Stage-B semantic similarity for the shortlist only.

The JD explicitly rewards embeddings-based retrieval experience, and dense
similarity helps catch latent fit ("built a recommendation system" without ever
writing the word "RAG"). We embed only the ~2,500 shortlisted candidates plus
the JD, so this stays well inside the 5-minute / CPU budget.

Two strict rules from the spec are honoured:
  * No network during ranking. We force HF offline mode; if the model isn't
    cached locally we fall back to a TF-IDF cosine that needs no download.
  * CPU only.

`SemanticScorer.score(candidate_texts, jd_text)` returns a numpy array of
similarities in [0, 1], one per candidate, regardless of the backend used.
"""

import os

import numpy as np

# Must be set before importing sentence_transformers / transformers so a missing
# local cache fails fast (raising) instead of attempting a network download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class SemanticScorer:
    def __init__(self, model_name="all-MiniLM-L6-v2", use_embeddings=True):
        self.model_name = model_name
        self.use_embeddings = use_embeddings
        self.backend = None  # "minilm" or "tfidf", set on first score()
        self._model = None

    def _try_load_model(self):
        if not self.use_embeddings:
            return None
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name, device="cpu")
            return model
        except Exception as exc:  # missing cache, no torch, etc. -> fall back
            print(f"   [semantic] MiniLM unavailable ({exc.__class__.__name__}); "
                  f"falling back to offline TF-IDF cosine.")
            return None

    def score(self, candidate_texts, jd_text):
        model = self._try_load_model()
        if model is not None:
            self.backend = "minilm"
            return self._score_minilm(model, candidate_texts, jd_text)
        self.backend = "tfidf"
        return self._score_tfidf(candidate_texts, jd_text)

    def _score_minilm(self, model, candidate_texts, jd_text):
        jd_vec = model.encode([jd_text], convert_to_numpy=True, normalize_embeddings=True)
        cand_vecs = model.encode(
            candidate_texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = cand_vecs @ jd_vec[0]            # cosine, vectors already normalized
        return self._to_unit(sims)

    def _score_tfidf(self, candidate_texts, jd_text):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import linear_kernel

        vec = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=50000, sublinear_tf=True
        )
        matrix = vec.fit_transform(candidate_texts + [jd_text])
        sims = linear_kernel(matrix[-1], matrix[:-1]).ravel()  # JD vs each candidate
        return self._to_unit(sims)

    @staticmethod
    def _to_unit(sims):
        """Map similarities to a comparable [0, 1] signal.

        Raw cosines differ wildly in scale between backends (MiniLM ~0.1-0.6,
        TF-IDF often ~0.0-0.05), so we min-max normalize across the shortlist.
        Semantic similarity is used as a *relative* signal within the candidate
        pool, which is backend-agnostic and robust."""
        sims = np.asarray(sims, dtype=float)
        sims = np.clip(sims, 0.0, None)
        lo, hi = float(sims.min()), float(sims.max())
        if hi - lo > 1e-9:
            sims = (sims - lo) / (hi - lo)
        return np.clip(sims, 0.0, 1.0)
