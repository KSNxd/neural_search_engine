
import sys
import json
import pandas as pd

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

from src.evaluation.metrics import (
    recall_at_k,
    mrr_at_k,
    ndcg_at_k
)

# Load queries
queries = {}

with open(ROOT / "datasets/scifact/queries.jsonl", encoding="utf-8") as f:
    for line in f:
        query = json.loads(line)
        queries[query["_id"]] = query["text"]

# Load relevance judgments
qrels = pd.read_csv(
    ROOT / "datasets/scifact/qrels/train.tsv",
    sep="\t",
    dtype={"query-id": str, "corpus-id": str}
)

relevance = defaultdict(set)

for _, row in qrels.iterrows():
    if int(row["score"]) > 0:
        relevance[row["query-id"]].add(row["corpus-id"])

# Initialize retrieval systems
print("\nInitializing BM25...")
bm25 = BM25Retriever(
    ROOT / "datasets/scifact/corpus.jsonl"
)

print("\nInitializing Dense Retriever...")
dense = DenseRetriever(
    ROOT / "datasets/scifact/corpus.jsonl"
)

hybrid = HybridRetriever(
    bm25_retriever=bm25,
    dense_retriever=dense,
    rrf_k=60,
    candidate_k=100
)

print("\nInitializing Cross-Encoder...")
reranker = CrossEncoderReranker()

# Evaluation configuration
K = 10
CANDIDATE_K = 100

hybrid_recall = []
hybrid_mrr = []
hybrid_ndcg = []

rerank_recall = []
rerank_mrr = []
rerank_ndcg = []

candidate_recall = []

print("\nEvaluating Hybrid + Cross-Encoder...")

for query_id, relevant_docs in relevance.items():

    query_text = queries[query_id]

    # Retrieve 100 candidates
    candidates = hybrid.search(
        query_text,
        top_k=CANDIDATE_K
    )

    candidate_ids = [
        result["doc_id"] for result in candidates
    ]

    candidate_recall.append(
        recall_at_k(
            candidate_ids,
            relevant_docs,
            CANDIDATE_K
        )
    )

    # Evaluate original hybrid top 10
    hybrid_ids = candidate_ids[:K]

    hybrid_recall.append(
        recall_at_k(hybrid_ids, relevant_docs, K)
    )

    hybrid_mrr.append(
        mrr_at_k(hybrid_ids, relevant_docs, K)
    )

    hybrid_ndcg.append(
        ndcg_at_k(hybrid_ids, relevant_docs, K)
    )

    # Rerank the 100 candidates
    reranked = reranker.rerank(
        query_text,
        candidates,
        top_k=K
    )

    reranked_ids = [
        result["doc_id"] for result in reranked
    ]

    rerank_recall.append(
        recall_at_k(reranked_ids, relevant_docs, K)
    )

    rerank_mrr.append(
        mrr_at_k(reranked_ids, relevant_docs, K)
    )

    rerank_ndcg.append(
        ndcg_at_k(reranked_ids, relevant_docs, K)
    )

# Results
print("\n========== RERANKING EVALUATION ==========")

print(f"Evaluated queries: {len(relevance)}")

print(
    f"\nCandidate Recall@{CANDIDATE_K}: "
    f"{sum(candidate_recall)/len(candidate_recall):.4f}"
)

print("\n--- Hybrid Retrieval ---")
print(f"Recall@{K}: {sum(hybrid_recall)/len(hybrid_recall):.4f}")
print(f"MRR@{K}:    {sum(hybrid_mrr)/len(hybrid_mrr):.4f}")
print(f"NDCG@{K}:   {sum(hybrid_ndcg)/len(hybrid_ndcg):.4f}")

print("\n--- Hybrid + Cross-Encoder ---")
print(f"Recall@{K}: {sum(rerank_recall)/len(rerank_recall):.4f}")
print(f"MRR@{K}:    {sum(rerank_mrr)/len(rerank_mrr):.4f}")
print(f"NDCG@{K}:   {sum(rerank_ndcg)/len(rerank_ndcg):.4f}")

print("\nEvaluation completed!")
