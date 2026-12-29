
import math


def recall_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]

    if not relevant:
        return 0.0

    hits = len(set(retrieved_k) & relevant)

    return hits / len(relevant)


def mrr_at_k(retrieved, relevant, k):
    for rank, doc_id in enumerate(retrieved[:k], start=1):

        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = 0.0

    for rank, doc_id in enumerate(retrieved[:k], start=1):

        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_relevant = min(len(relevant), k)

    if ideal_relevant == 0:
        return 0.0

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg
