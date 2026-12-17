
import json
import sys


def extract_representative_words(words: list[str]) -> list[str]:
    if not isinstance(words, list) or not all(isinstance(word, str) for word in words):
        raise ValueError("words must be an array of strings")

    words = list(dict.fromkeys(word.strip() for word in words if word.strip()))
    if len(words) < 2:
        return []

    import hdbscan
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BM-K/KoSimCSE-roberta-multitask")
    vectors = model.encode(words, normalize_embeddings=True)
    labels = hdbscan.HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        metric="euclidean"
    ).fit_predict(vectors)

    clusters = {}
    for index, label in enumerate(labels):
        if label != -1:
            clusters.setdefault(label, []).append(index)

    representative_words = []
    for indices in clusters.values():
        cluster_vectors = vectors[indices]
        center = np.mean(cluster_vectors, axis=0)
        similarities = cluster_vectors @ center / (
            np.linalg.norm(cluster_vectors, axis=1) * np.linalg.norm(center)
        )
        representative_words.append(words[indices[int(np.argmax(similarities))]])

    return representative_words


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        print(json.dumps(extract_representative_words(request.get("words")), ensure_ascii=False))
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
