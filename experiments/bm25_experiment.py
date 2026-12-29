
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.bm25 import BM25Retriever

corpus_path = ROOT / "datasets/scifact/corpus.jsonl"

retriever = BM25Retriever(corpus_path)

query = "0-dimensional biomaterials lack inductive properties"

results = retriever.search(query, top_k=5)

print("\nQuery:", query)
print("\nTop 5 Results:\n")

for rank, result in enumerate(results, 1):

    print(f"Rank: {rank}")
    print(f"Document ID: {result['doc_id']}")
    print(f"Title: {result['title']}")
    print(f"BM25 Score: {result['score']:.4f}")
    print("-" * 70)
