
import sys
import pandas as pd
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.bm25 import BM25Retriever
from src.evaluation.metrics import (
    recall_at_k,
    mrr_at_k,
    ndcg_at_k
)

# --------------------------------
# Load queries
# --------------------------------

queries = {}

with open(ROOT / "datasets/scifact/queries.jsonl",
          encoding="utf-8") as f:

    import json

    for line in f:
        query = json.loads(line)
        queries[query["_id"]] = query["text"]


# --------------------------------
# Load training relevance judgments
# --------------------------------

qrels = pd.read_csv(
    ROOT / "datasets/scifact/qrels/train.tsv",
    sep="\t",
    dtype={"query-id": str, "corpus-id": str}
)

relevance = defaultdict(set)

for _, row in qrels.iterrows():

    if int(row["score"]) > 0:
        relevance[row["query-id"]].add(row["corpus-id"])


# --------------------------------
# Initialize BM25
# --------------------------------

retriever = BM25Retriever(
    ROOT / "datasets/scifact/corpus.jsonl"
)

# --------------------------------
# Evaluate
# --------------------------------

K = 10

recall_scores = []
mrr_scores = []
ndcg_scores = []

print("\nEvaluating BM25...")
print("Number of queries:", len(relevance))

for query_id, relevant_docs in relevance.items():

    query_text = queries[query_id]

    results = retriever.search(query_text, top_k=K)

    retrieved_ids = [
        result["doc_id"] for result in results
    ]

    recall_scores.append(
        recall_at_k(retrieved_ids, relevant_docs, K)
    )

    mrr_scores.append(
        mrr_at_k(retrieved_ids, relevant_docs, K)
    )

    ndcg_scores.append(
        ndcg_at_k(retrieved_ids, relevant_docs, K)
    )


# --------------------------------
# Display results
# --------------------------------

print("\n========== BM25 EVALUATION ==========")

print(f"Evaluated queries: {len(relevance)}")

print(f"Recall@{K}: {sum(recall_scores)/len(recall_scores):.4f}")

print(f"MRR@{K}:    {sum(mrr_scores)/len(mrr_scores):.4f}")

print(f"NDCG@{K}:   {sum(ndcg_scores)/len(ndcg_scores):.4f}")

print("\nEvaluation completed!")
