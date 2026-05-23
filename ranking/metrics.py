import numpy as np

def ndcg_at_k(relevances, k):
    """
    relevances: list of relevance scores in ranked order
                e.g. [5, 2, 4, 0, 1] means item at pos 1 has relevance 5
    k: how many positions to consider
    """
    relevances = np.array(relevances[:k], dtype=float)

    # DCG: sum of (relevance / log2(position+1))
    positions = np.arange(1, len(relevances) + 1)
    dcg = np.sum(relevances / np.log2(positions + 1))

    # IDCG: best possible DCG (sort relevances descending)
    ideal = np.sort(relevances)[::-1]
    idcg = np.sum(ideal / np.log2(positions + 1))

    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(relevances, k):
    """
    relevances: list of 0/1 (relevant or not) in ranked order
    """
    relevances = np.array(relevances[:k], dtype=float)
    if relevances.sum() == 0:
        return 0.0

    precisions = []
    n_relevant  = 0

    for i, rel in enumerate(relevances):
        if rel > 0:
            n_relevant += 1
            precisions.append(n_relevant / (i + 1))

    return np.mean(precisions)

def mrr_at_k(relevances, k):
    """
    relevances: list of 0/1 in ranked order
    """
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


if __name__ == "__main__":
    # Our example from above: positions 1,3 are relevant
    ranked_relevant = [1, 0, 1, 0, 0]   # binary: relevant or not
    ranked_ratings  = [5, 2, 4, 0, 1]   # graded: actual ratings

    print("MRR@5  :", mrr_at_k(ranked_relevant, k=5))
    print("MAP@5  :", map_at_k(ranked_relevant, k=5))
    print("NDCG@5 :", ndcg_at_k(ranked_ratings,  k=5))
