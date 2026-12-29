
from sentence_transformers import CrossEncoder
import torch

class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading Cross-Encoder: {model_name}")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available!")
        
        self.model = CrossEncoder(model_name, device="cuda")

        print("Cross-Encoder device:", self.model.device)

    def rerank(self, query, candidates, top_k=10):

        if not candidates:
            return []

        # Construct query-document pairs
        pairs = [
            (query, candidate["title"] + " " + candidate["text"])
            for candidate in candidates
        ]

        # Predict relevance scores
        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=True
        )

        # Attach scores to candidate documents
        reranked = []

        for candidate, score in zip(candidates, scores):

            result = candidate.copy()
            result["score"] = float(score)

            reranked.append(result)

        # Sort by Cross-Encoder scores
        reranked.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return reranked[:top_k]
