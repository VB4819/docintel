def rrf(rankings: list[list], k: int = 60) -> list:
    """Reciprocal Rank Fusion: score(d) = sum of 1 / (k + rank)."""
    scores: dict = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
