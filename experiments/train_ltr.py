
import sys
import json
import joblib
import pandas as pd

from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

from lightgbm import LGBMRanker, early_stopping, log_evaluation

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
RANDOM_STATE = 42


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
# Load relevance judgments
# --------------------------------------------------

qrels = pd.read_csv(
    ROOT / "datasets/scifact/qrels/train.tsv",
    sep="\t",
    dtype={"query-id": str, "corpus-id": str}
)

relevance = defaultdict(set)

for _, row in qrels.iterrows():
    if int(row["score"]) > 0:
        relevance[row["query-id"]].add(row["corpus-id"])


# --------------------------------------------------
# Split by query ID
# --------------------------------------------------

query_ids = list(relevance.keys())

train_ids, val_ids = train_test_split(
    query_ids,
    test_size=0.2,
    random_state=RANDOM_STATE
)

print("Training queries:", len(train_ids))
print("Validation queries:", len(val_ids))


# --------------------------------------------------
# Initialize retrieval components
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
# Generate feature datasets
# --------------------------------------------------

def build_records(selected_query_ids, dataset_name):

    records = []

    print(f"\nGenerating {dataset_name} features...")

    for i, query_id in enumerate(selected_query_ids, start=1):

        query_text = queries[query_id]
        relevant_docs = relevance[query_id]

        # Individual retrieval results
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

        # Cross-Encoder scores
        ce_results = reranker.rerank(
            query_text,
            candidates,
            top_k=CANDIDATE_K
        )

        # Extract features
        features, candidate_ids = extract_features(
            query=query_text,
            candidates=candidates,
            bm25_results=bm25_results,
            dense_results=dense_results,
            cross_encoder_results=ce_results,
            bm25_tokenize=bm25.tokenize
        )

        # Binary relevance labels
        labels = [
            int(doc_id in relevant_docs)
            for doc_id in candidate_ids
        ]

        ce_ids = [
            result["doc_id"]
            for result in ce_results
        ]

        records.append({
            "query_id": query_id,
            "X": pd.DataFrame(
                features,
                columns=FEATURE_NAMES
            ),
            "labels": labels,
            "candidate_ids": candidate_ids,
            "ce_ids": ce_ids,
            "relevant_docs": relevant_docs
        })

        if i % 50 == 0 or i == len(selected_query_ids):
            print(
                f"Processed {i}/{len(selected_query_ids)} queries"
            )

    return records


train_records = build_records(train_ids, "training")
val_records = build_records(val_ids, "validation")


# --------------------------------------------------
# Prepare grouped ranking data
# --------------------------------------------------

def prepare_grouped_data(records):

    all_features = []
    all_labels = []
    groups = []

    skipped = 0

    for record in records:

        labels = record["labels"]

        # Skip queries with no relevant candidates
        if sum(labels) == 0:
            skipped += 1
            continue

        all_features.append(record["X"])
        all_labels.extend(labels)
        groups.append(len(labels))

    if not all_features:
        raise ValueError(
            "No queries with relevant retrieved candidates."
        )

    X = pd.concat(all_features, ignore_index=True)
    y = pd.Series(all_labels)

    print("Usable query groups:", len(groups))
    print("Skipped groups without positive candidates:", skipped)

    return X, y, groups


print("\nPreparing training data...")

X_train, y_train, train_groups = prepare_grouped_data(
    train_records
)

print("\nPreparing validation data...")

X_val, y_val, val_groups = prepare_grouped_data(
    val_records
)


# --------------------------------------------------
# Train LambdaMART
# --------------------------------------------------

print("\nTraining LightGBM LambdaMART...")

ranker = LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    reg_lambda=1.0,
    label_gain=[0, 1],
    random_state=RANDOM_STATE,
    verbosity=-1
)

ranker.fit(
    X_train,
    y_train,
    group=train_groups,
    eval_set=[(X_val, y_val)],
    eval_group=[val_groups],
    eval_at=[10],
    callbacks=[
        early_stopping(30),
        log_evaluation(50)
    ]
)


# --------------------------------------------------
# Evaluate on validation queries
# --------------------------------------------------

hybrid_recall = []
hybrid_mrr = []
hybrid_ndcg = []

ce_recall = []
ce_mrr = []
ce_ndcg = []

ltr_recall = []
ltr_mrr = []
ltr_ndcg = []

candidate_recall = []

print("\nEvaluating validation queries...")

for record in val_records:

    relevant = record["relevant_docs"]

    hybrid_ids = record["candidate_ids"]
    ce_ids = record["ce_ids"]

    predictions = ranker.predict(record["X"])

    ranked_indices = predictions.argsort()[::-1]

    ltr_ids = [
        hybrid_ids[idx]
        for idx in ranked_indices
    ]

    # Candidate recall
    candidate_recall.append(
        recall_at_k(hybrid_ids, relevant, CANDIDATE_K)
    )

    # Hybrid
    hybrid_recall.append(
        recall_at_k(hybrid_ids, relevant, K)
    )
    hybrid_mrr.append(
        mrr_at_k(hybrid_ids, relevant, K)
    )
    hybrid_ndcg.append(
        ndcg_at_k(hybrid_ids, relevant, K)
    )

    # Cross-Encoder
    ce_recall.append(
        recall_at_k(ce_ids, relevant, K)
    )
    ce_mrr.append(
        mrr_at_k(ce_ids, relevant, K)
    )
    ce_ndcg.append(
        ndcg_at_k(ce_ids, relevant, K)
    )

    # LambdaMART
    ltr_recall.append(
        recall_at_k(ltr_ids, relevant, K)
    )
    ltr_mrr.append(
        mrr_at_k(ltr_ids, relevant, K)
    )
    ltr_ndcg.append(
        ndcg_at_k(ltr_ids, relevant, K)
    )


def print_metrics(name, recall, mrr, ndcg):

    print(f"\n--- {name} ---")

    print(f"Recall@{K}: {sum(recall)/len(recall):.4f}")
    print(f"MRR@{K}:    {sum(mrr)/len(mrr):.4f}")
    print(f"NDCG@{K}:   {sum(ndcg)/len(ndcg):.4f}")


print("\n========== LTR VALIDATION RESULTS ==========")

print("Validation queries:", len(val_records))

print(
    f"Candidate Recall@{CANDIDATE_K}: "
    f"{sum(candidate_recall)/len(candidate_recall):.4f}"
)

print_metrics(
    "Hybrid RRF",
    hybrid_recall,
    hybrid_mrr,
    hybrid_ndcg
)

print_metrics(
    "Hybrid + Cross-Encoder",
    ce_recall,
    ce_mrr,
    ce_ndcg
)

print_metrics(
    "Hybrid + Cross-Encoder + LambdaMART",
    ltr_recall,
    ltr_mrr,
    ltr_ndcg
)


# --------------------------------------------------
# Save trained model
# --------------------------------------------------

model_dir = ROOT / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": ranker,
        "feature_names": FEATURE_NAMES
    },
    model_dir / "ltr_ranker.joblib"
)

print("\nBest iteration:", ranker.best_iteration_)
print("Model saved to models/ltr_ranker.joblib")
print("\nLTR experiment completed!")
