
import sys
import json
import joblib
import pandas as pd

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

from src.ranking.feature_builder import (
    FEATURE_NAMES,
    extract_features
)

from src.evaluation.metrics import (
    recall_at_k,
    mrr_at_k,
    ndcg_at_k
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

K = 10
CANDIDATE_K = 100


# --------------------------------------------------
# Load trained LambdaMART model
# --------------------------------------------------

print("Loading trained LambdaMART model...")

artifact = joblib.load(
    ROOT / "models/ltr_ranker.joblib"
)

ranker = artifact["model"]

if artifact["feature_names"] != FEATURE_NAMES:
    raise ValueError("Feature names do not match trained model.")

print("Model loaded successfully.")


# --------------------------------------------------
# Load queries
# --------------------------------------------------

queries = {}

with open(
    ROOT / "datasets/scifact/queries.jsonl",
    encoding="utf-8"
) as f:

    for line in f:
        query = json.loads(line)
        queries[query["_id"]] = query["text"]


# --------------------------------------------------
# Load TEST relevance judgments
# --------------------------------------------------

print("\nLoading test qrels...")

qrels = pd.read_csv(
    ROOT / "datasets/scifact/qrels/test.tsv",
    sep="\t",
    dtype={"query-id": str, "corpus-id": str}
)

relevance = defaultdict(set)

for _, row in qrels.iterrows():

    if int(row["score"]) > 0:
        relevance[row["query-id"]].add(row["corpus-id"])

print("Test queries:", len(relevance))


# --------------------------------------------------
# Initialize retrieval systems
# --------------------------------------------------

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
    candidate_k=CANDIDATE_K
)

print("\nInitializing Cross-Encoder...")

reranker = CrossEncoderReranker()


# --------------------------------------------------
# Metric storage
# --------------------------------------------------

methods = [
    "BM25",
    "Dense",
    "Hybrid",
    "Cross-Encoder",
    "LambdaMART"
]

metrics = {
    method: {
        "recall": [],
        "mrr": [],
        "ndcg": []
    }
    for method in methods
}

candidate_recalls = []


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

print("\n========== FINAL TEST EVALUATION ==========")

for i, (query_id, relevant_docs) in enumerate(
    relevance.items(), start=1
):

    query_text = queries[query_id]

    # Individual retrieval
    bm25_results = bm25.search(
        query_text, top_k=CANDIDATE_K
    )

    dense_results = dense.search(
        query_text, top_k=CANDIDATE_K
    )

    # Hybrid candidates
    candidates = hybrid.search(
        query_text, top_k=CANDIDATE_K
    )

    candidate_ids = [
        result["doc_id"] for result in candidates
    ]

    candidate_recalls.append(
        recall_at_k(
            candidate_ids,
            relevant_docs,
            CANDIDATE_K
        )
    )

    # Cross-Encoder reranking
    ce_results = reranker.rerank(
        query_text,
        candidates,
        top_k=CANDIDATE_K
    )

    # LambdaMART feature extraction
    features, feature_doc_ids = extract_features(
        query=query_text,
        candidates=candidates,
        bm25_results=bm25_results,
        dense_results=dense_results,
        cross_encoder_results=ce_results,
        bm25_tokenize=bm25.tokenize
    )

    X = pd.DataFrame(
        features,
        columns=FEATURE_NAMES
    )

    predictions = ranker.predict(X)

    ranked_indices = predictions.argsort()[::-1]

    ltr_ids = [
        feature_doc_ids[idx]
        for idx in ranked_indices
    ]

    # Prepare rankings
    rankings = {
        "BM25": [
            result["doc_id"] for result in bm25_results
        ],
        "Dense": [
            result["doc_id"] for result in dense_results
        ],
        "Hybrid": candidate_ids,
        "Cross-Encoder": [
            result["doc_id"] for result in ce_results
        ],
        "LambdaMART": ltr_ids
    }

    # Calculate metrics
    for method, retrieved_ids in rankings.items():

        metrics[method]["recall"].append(
            recall_at_k(retrieved_ids, relevant_docs, K)
        )

        metrics[method]["mrr"].append(
            mrr_at_k(retrieved_ids, relevant_docs, K)
        )

        metrics[method]["ndcg"].append(
            ndcg_at_k(retrieved_ids, relevant_docs, K)
        )

    if i % 25 == 0 or i == len(relevance):
        print(f"Evaluated {i}/{len(relevance)} queries")


# --------------------------------------------------
# Print final results
# --------------------------------------------------

print("\n========== FINAL TEST RESULTS ==========")

print(f"Evaluated queries: {len(relevance)}")

print(
    f"Candidate Recall@{CANDIDATE_K}: "
    f"{sum(candidate_recalls)/len(candidate_recalls):.4f}"
)

print(
    f"\n{'Method':<18} "
    f"{'Recall@10':>12} "
    f"{'MRR@10':>12} "
    f"{'NDCG@10':>12}"
)

print("-" * 58)

for method in methods:

    recall = sum(metrics[method]["recall"]) / len(relevance)
    mrr = sum(metrics[method]["mrr"]) / len(relevance)
    ndcg = sum(metrics[method]["ndcg"]) / len(relevance)

    print(
        f"{method:<18} "
        f"{recall:>12.4f} "
        f"{mrr:>12.4f} "
        f"{ndcg:>12.4f}"
    )

print("\nFinal test evaluation completed!")
