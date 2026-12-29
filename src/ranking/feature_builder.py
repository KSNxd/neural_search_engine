
FEATURE_NAMES = [
    "bm25_score",
    "dense_score",
    "rrf_score",
    "cross_encoder_score",
    "bm25_rank",
    "dense_rank",
    "title_overlap",
    "title_overlap_ratio",
    "document_length",
    "query_length"
]


def extract_features(
    query,
    candidates,
    bm25_results,
    dense_results,
    cross_encoder_results,
    bm25_tokenize
):
    bm25_map = {
        result["doc_id"]: (result["score"], rank)
        for rank, result in enumerate(bm25_results, start=1)
    }

    dense_map = {
        result["doc_id"]: (result["score"], rank)
        for rank, result in enumerate(dense_results, start=1)
    }

    ce_map = {
        result["doc_id"]: result["score"]
        for result in cross_encoder_results
    }

    query_tokens = set(bm25_tokenize(query))
    query_length = len(query_tokens)

    rows = []
    candidate_ids = []

    for candidate in candidates:

        doc_id = candidate["doc_id"]

        bm25_score, bm25_rank = bm25_map.get(
            doc_id, (0.0, 101)
        )

        dense_score, dense_rank = dense_map.get(
            doc_id, (0.0, 101)
        )

        ce_score = ce_map.get(doc_id, 0.0)

        title_tokens = set(
            bm25_tokenize(candidate["title"])
        )

        overlap = len(query_tokens & title_tokens)

        full_text_tokens = bm25_tokenize(
            candidate["title"] + " " + candidate["text"]
        )

        features = [
            float(bm25_score),
            float(dense_score),
            float(candidate["score"]),
            float(ce_score),
            float(bm25_rank),
            float(dense_rank),
            float(overlap),
            float(overlap / max(query_length, 1)),
            float(len(full_text_tokens)),
            float(query_length)
        ]

        rows.append(features)
        candidate_ids.append(doc_id)

    return rows, candidate_ids
