"""
Hybrid Legal Retriever for AI Lawyer.
Combines Dense Semantic Vector Search (ChromaDB + Gemini) with 
Sparse Exact-Keyword Search (BM25) using Reciprocal Rank Fusion (RRF).
"""

import math
import re
import os
import logging
from typing import List, Dict, Any, Tuple
from collections import Counter

logger = logging.getLogger(__name__)


class PureBM25:
    """Zero-dependency, high-speed BM25Okapi implementation for statutory keywords."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[List[str]] = []
        self.doc_ids: List[str] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        self.df: Dict[str, int] = Counter()
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b\w+\b', text.lower())

    def index(self, documents: List[Dict[str, Any]]) -> None:
        self.corpus = []
        self.doc_ids = []
        self.doc_lengths = []
        self.df = Counter()
        self.n_docs = len(documents)

        for doc in documents:
            tokens = self._tokenize(doc["content"])
            self.corpus.append(tokens)
            self.doc_ids.append(doc["chunk_id"])
            self.doc_lengths.append(len(tokens))
            for word in set(tokens):
                self.df[word] += 1

        self.avg_doc_len = sum(self.doc_lengths) / self.n_docs if self.n_docs > 0 else 0.0

        for word, freq in self.df.items():
            # Standard Lucene/BM25 IDF formula
            self.idf[word] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        query_tokens = self._tokenize(query)
        scores = []

        for idx, doc_tokens in enumerate(self.corpus):
            doc_len = self.doc_lengths[idx]
            tf = Counter(doc_tokens)
            score = 0.0

            for q in query_tokens:
                if q in tf:
                    freq = tf[q]
                    idf = self.idf.get(q, 0.0)
                    numerator = freq * (self.k1 + 1.0)
                    denominator = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avg_doc_len or 1.0)))
                    score += idf * (numerator / denominator)

            if score > 0:
                scores.append((self.doc_ids[idx], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class HybridLegalRetriever:
    """
    Hybrid Retriever merging Dense Semantic Embeddings and Sparse BM25 Keyword Search
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, persist_dir: str = None, collection_name: str = "ai_lawyer_acts"):
        self.bm25 = PureBM25()
        self.doc_lookup: Dict[str, Dict[str, Any]] = {}
        self.gemini_client = None
        self.chroma_collection = None
        self._init_chroma(persist_dir, collection_name)

    def _get_gemini_client(self):
        if not self.gemini_client:
            api_key = os.environ.get("GEMINI_API_KEY")
            if api_key:
                try:
                    from google import genai
                    self.gemini_client = genai.Client(api_key=api_key)
                except Exception as e:
                    logger.warning(f"Could not init Gemini: {e}")
        return self.gemini_client

    def _embed(self, text: str) -> List[float]:
        client = self._get_gemini_client()
        if client:
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=text[:2000]
                )
                if res and res.embeddings:
                    return res.embeddings[0].values
            except Exception:
                pass
        # Fallback hash embedding
        import hashlib
        h = hashlib.sha256(text.encode('utf-8')).digest()
        return [float(b) / 255.0 for b in h] * 96

    def _init_chroma(self, persist_dir: str, collection_name: str):
        try:
            import chromadb
            from chromadb.config import Settings
            if persist_dir:
                client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
            else:
                client = chromadb.Client(settings=Settings(anonymized_telemetry=False))
            self.chroma_collection = client.get_or_create_collection(name=collection_name)
        except Exception as e:
            logger.warning(f"ChromaDB init fallback: {e}")

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Indexes documents in both Sparse (BM25) and Dense (ChromaDB) stores."""
        for doc in documents:
            self.doc_lookup[doc["chunk_id"]] = doc

        # 1. Index in BM25
        self.bm25.index(documents)

        # 2. Index in ChromaDB
        if self.chroma_collection:
            ids = [d["chunk_id"] for d in documents]
            texts = [d["content"] for d in documents]
            metas = [{k: str(v) for k, v in d.items() if k != "content"} for d in documents]
            embeddings = [self._embed(t) for t in texts]

            try:
                self.chroma_collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metas
                )
            except Exception as e:
                logger.warning(f"Chroma insertion notice: {e}")

    def retrieve(self, query: str, top_k: int = 5, rrf_k: int = 60) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval:
        1. BM25 rank: matches exact section numbers, statutory words
        2. Vector rank: matches conceptual descriptions, layperson grievances
        3. Reciprocal Rank Fusion: combines both signals mathematically
        """
        rrf_scores: Dict[str, float] = {}

        # 1. BM25 Sparse Search
        bm25_results = self.bm25.search(query, top_k=top_k * 2)
        for rank, (doc_id, score) in enumerate(bm25_results, 1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        # 2. ChromaDB Dense Search
        if self.chroma_collection:
            try:
                q_emb = self._embed(query)
                c_res = self.chroma_collection.query(
                    query_embeddings=[q_emb],
                    n_results=min(top_k * 2, len(self.doc_lookup))
                )
                if c_res and c_res.get("ids") and len(c_res["ids"]) > 0:
                    for rank, doc_id in enumerate(c_res["ids"][0], 1):
                        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
            except Exception as e:
                logger.warning(f"Chroma query notice: {e}")

        # 3. Sort by combined RRF score
        sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        final_docs = []
        for doc_id, rrf_score in sorted_ids:
            if doc_id in self.doc_lookup:
                item = dict(self.doc_lookup[doc_id])
                item["rrf_score"] = round(rrf_score, 5)
                final_docs.append(item)

        return final_docs
