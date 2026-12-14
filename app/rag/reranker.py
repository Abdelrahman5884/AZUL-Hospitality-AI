class BGE_Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder("BAAI/bge-reranker-v2-m3")

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 3,
        min_score: float | None = None,
    ) -> list[dict]:
        """Rank retrieved documents by cross-encoder relevance.

        The previous implementation used a relative score ratio. That is not
        a reliable relevance test because reranker scores are model logits and
        the ratio can keep very weak results whenever the best result is also
        weak. By default we only rank the candidates and let the answer layer
        decide whether the evidence actually supports the guest's question.
        An absolute score gate can be enabled explicitly when calibrated on
        real evaluation data.
        """
        if not documents or top_k <= 0:
            return []

        pairs = []
        for document in documents:
            question = document.get("question") or ""
            answer = document.get("answer") or ""
            pairs.append((query, f"{question}\\n{answer}"))

        scores = self.model.predict(pairs)

        reranked = []
        for document, score in zip(documents, scores):
            result = dict(document)
            result["reranker_score"] = float(score)
            reranked.append(result)

        reranked.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        if min_score is not None:
            reranked = [
                result
                for result in reranked
                if result["reranker_score"] >= min_score
            ]

        return reranked[:top_k]
