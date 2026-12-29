
class HybridRetriever:

    def __init__(self, bm25_retriever, dense_retriever,
                 rrf_k=60, candidate_k=100):

        self.bm25 = bm25_retriever
        self.dense = dense_retriever

        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query, top_k=10):

        # Retrieve candidates from both systems
        bm25_results = self.bm25.search(
            query, top_k=self.candidate_k
        )

        dense_results = self.dense.search(
            query, top_k=self.candidate_k
        )

        fused_scores = {}
        documents = {}

        # Fuse BM25 rankings
        for rank, result in enumerate(bm25_results, start=1):

            doc_id = result["doc_id"]

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0)
                + 1 / (self.rrf_k + rank)
            )

            documents[doc_id] = result

        # Fuse dense rankings
        for rank, result in enumerate(dense_results, start=1):

            doc_id = result["doc_id"]

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0)
                + 1 / (self.rrf_k + rank)
            )

            documents[doc_id] = result

        # Sort by fused score
        ranked_docs = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        results = []

        for doc_id, score in ranked_docs[:top_k]:

            result = documents[doc_id].copy()
            result["score"] = score

            results.append(result)

        return results
