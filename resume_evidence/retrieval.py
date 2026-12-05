"""True retrieval: BM25 + TF-IDF RRF, optional local dense reranking."""
from collections import Counter
import math
import re
from .documents import Chunk


def tokenize(text: str) -> list[str]:
    return [t.rstrip(".") for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9+#.\-]*", text.casefold())]


class Retriever:
    def __init__(self, chunks: list[Chunk], use_dense: bool = False):
        if not chunks:
            raise ValueError("No resume chunks to index")
        self.chunks = chunks
        self.docs = [tokenize(c.text + " " + c.section) for c in chunks]
        self.freqs = [Counter(d) for d in self.docs]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = max(1, sum(self.lengths) / len(chunks))
        self.df = Counter(t for d in self.docs for t in set(d))
        self.use_dense = use_dense
        self._dense_model = None
        self._dense_vectors = None
        self._tfidf = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self._tfidf_matrix = self._tfidf.fit_transform([c.text + " " + c.section for c in chunks])
        except ValueError:
            self._tfidf = None
        if use_dense:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Dense retrieval requires `pip install -r requirements-dense.txt`") from exc
            self._dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self._dense_vectors = self._dense_model.encode([c.text for c in chunks], normalize_embeddings=True)

    def _bm25(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        n = len(self.docs)
        scores = []
        for i, freq in enumerate(self.freqs):
            score = 0.0
            for term in terms:
                if term not in freq:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                tf = freq[term]
                score += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg_len))
            scores.append(score)
        return scores

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        from numpy import argsort
        n = len(self.chunks)
        if n == 1:
            return [(self.chunks[0], 1.0)]
        scores = self._bm25(query)
        rankings = [list(argsort(-__import__("numpy").array(scores)))]
        if self._tfidf is not None:
            v = self._tfidf.transform([query])
            sim = (self._tfidf_matrix @ v.T).toarray().ravel()
            rankings.append(list(argsort(-sim)))
        if self._dense_model is not None:
            v = self._dense_model.encode([query], normalize_embeddings=True)[0]
            dense_sim = self._dense_vectors @ v
            rankings.append(list(argsort(-dense_sim)))
        rrf = [0.0] * n
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                rrf[int(idx)] += 1.0 / (60 + rank + 1)
        # Prioritize rare exact query terms across the entire resume, not just
        # approximate matches on shared context words. Still retain RRF ranking.
        terms = {t.rstrip('.') for t in tokenize(query) if len(t.rstrip('.')) >= 2}
        weights = {t: math.log(1+n/(1+self.df[t])) for t in terms if self.df[t]}
        rare = {t:w for t,w in weights.items() if self.df[t] <= max(2,n/4)}
        anchors = [sum(w for t,w in rare.items() if t in freq) for freq in self.freqs]
        indices = sorted(range(n), key=lambda idx: (rrf[idx] + 0.015*anchors[idx]), reverse=True)[:k]
        return [(self.chunks[i], round(rrf[i], 7)) for i in indices]


def select_context(atoms, retriever: Retriever, max_chars: int = 16000, top_k: int = 3):
    """Round-robin evidence allocation so one large requirement cannot crowd out others."""
    matches = {a.id: retriever.search(a.text, top_k) for a in atoms}
    selected: list[Chunk] = []
    used = set()
    size = 0
    for rank in range(top_k):
        for atom in atoms:
            pairs = matches[atom.id]
            if rank >= len(pairs):
                continue
            chunk = pairs[rank][0]
            additional = len(chunk.text) + len(chunk.section) + 24
            if chunk.id not in used and size + additional <= max_chars:
                selected.append(chunk)
                used.add(chunk.id)
                size += additional
    # Context pointers only refer to passages actually sent to the model.
    pointers = {atom.id: [c.id for c, _ in matches[atom.id] if c.id in used] for atom in atoms}
    return selected, pointers
