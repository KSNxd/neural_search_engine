
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseRetriever:

    def __init__(
        self,
        corpus_path,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.corpus_path = Path(corpus_path)
        self.model_name = model_name

        self.documents = {}
        self.doc_ids = []
        self.index = None

        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

        self._load_corpus()
        self._build_index()

    def _load_corpus(self):
        print("Loading corpus...")

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)

                doc_id = doc["_id"]
                text = doc["title"] + " " + doc["text"]

                self.documents[doc_id] = {
                    "title": doc["title"],
                    "text": doc["text"],
                    "full_text": text
                }

                self.doc_ids.append(doc_id)

        print(f"Loaded {len(self.documents)} documents.")

    def _build_index(self):
        print("Generating document embeddings...")

        texts = [
            self.documents[doc_id]["full_text"]
            for doc_id in self.doc_ids
        ]

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(embeddings, dtype="float32")

        dimension = embeddings.shape[1]

        print("Building FAISS index...")

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(f"Indexed {self.index.ntotal} document vectors.")

    def search(self, query, top_k=10):

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            doc_id = self.doc_ids[idx]
            doc = self.documents[doc_id]

            results.append({
                "doc_id": doc_id,
                "title": doc["title"],
                "score": float(score),
                "text": doc["text"]
            })

        return results
    