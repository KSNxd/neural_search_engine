
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, corpus_path):
        self.corpus_path = Path(corpus_path)

        self.documents = {}
        self.tokenized_corpus = []

        self.model = None

        self._load_corpus()
        self._build_index()

    def tokenize(self, text):
        text = text.lower()
        return re.findall(r"\b\w+\b", text)

    def _load_corpus(self):

        with open(self.corpus_path, "r", encoding="utf-8") as f:

            for line in f:
                doc = json.loads(line)

                doc_id = doc["_id"]

                # Include title and abstract
                text = doc["title"] + " " + doc["text"]

                self.documents[doc_id] = {
                    "title": doc["title"],
                    "text": doc["text"],
                    "full_text": text
                }

    def _build_index(self):

        print("Tokenizing documents...")

        for doc in self.documents.values():
            tokens = self.tokenize(doc["full_text"])
            self.tokenized_corpus.append(tokens)

        print("Building BM25 index...")

        self.model = BM25Okapi(self.tokenized_corpus)

        print(f"Indexed {len(self.documents)} documents.")

    def search(self, query, top_k=10):

        query_tokens = self.tokenize(query)

        scores = self.model.get_scores(query_tokens)

        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []

        doc_ids = list(self.documents.keys())

        for idx in ranked_indices:

            doc_id = doc_ids[idx]

            results.append({
                "doc_id": doc_id,
                "title": self.documents[doc_id]["title"],
                "score": float(scores[idx]),
                "text": self.documents[doc_id]["text"]
            })

        return results
