"""Semantic keyword grouping worker for the Node server."""
from __future__ import annotations

import json
import os
import re
import sys
import traceback
import unicodedata

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_NAME = "BM-K/KoSimCSE-roberta-multitask"
_model = None
_tokenizer = None


def _get_model():
    global _model, _tokenizer
    if _model is None:
        import hdbscan  # noqa: F401 - preload during warmup
        import numpy  # noqa: F401 - preload during warmup
        import torch  # noqa: F401 - preload during warmup
        from transformers import AutoModel, AutoTokenizer

        try:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
            _model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        except OSError:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.eval()

    return _model, _tokenizer


def _key(word: str) -> str:
    normalized = unicodedata.normalize("NFKC", word).strip().casefold()
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)


def cluster_words(values: list[str]) -> dict:
    """Return HDBSCAN clusters, a central representative for each, and noise."""
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise ValueError("words must be an array of strings")

    words: list[str] = []
    seen: set[str] = set()
    for value in values:
        display = unicodedata.normalize("NFC", value).strip()
        key = _key(display)
        if key and key not in seen:
            words.append(display)
            seen.add(key)

    if len(words) < 2:
        return {"clusters": [], "representativeWords": [], "noiseWords": words}

    import hdbscan
    import numpy as np

    model, tokenizer = _get_model()
    import torch

    batches = []
    for start in range(0, len(words), 32):
        features = tokenizer(
            words[start:start + 32],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            token_embeddings = model(**features).last_hidden_state
            mask = features["attention_mask"].unsqueeze(-1)
            embeddings = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        batches.append(embeddings.cpu().numpy())
    vectors = np.vstack(batches)
    labels = hdbscan.HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        metric="euclidean",
    ).fit_predict(vectors)

    clusters = []
    for label in sorted(int(value) for value in set(labels) if value >= 0):
        indices = np.flatnonzero(labels == label)
        cluster_vectors = vectors[indices]
        center = np.mean(cluster_vectors, axis=0)
        center_norm = np.linalg.norm(center)
        if center_norm == 0:
            representative_index = int(indices[0])
        else:
            similarities = cluster_vectors @ center / (
                np.linalg.norm(cluster_vectors, axis=1) * center_norm
            )
            representative_index = int(indices[int(np.argmax(similarities))])
        clusters.append({
            "id": label,
            "representative": words[representative_index],
            "terms": [words[int(index)] for index in indices],
        })

    noise_words = [words[index] for index, label in enumerate(labels) if label == -1]
    return {
        "clusters": clusters,
        "representativeWords": [cluster["representative"] for cluster in clusters],
        "noiseWords": noise_words,
    }


def extract_representative_words(words: list[str]) -> list[str]:
    return cluster_words(words)["representativeWords"]


def _write_worker_response(request: dict, output_stream) -> None:
    request_id = request.get("id")
    try:
        if request.get("warmup"):
            _get_model()
            response = {"id": request_id, "result": []}
        else:
            result = extract_representative_words(request.get("words"))
            response = {"id": request_id, "result": result}
    except Exception as error:  # Keep the worker alive for the next request.
        traceback.print_exc(file=sys.stderr)
        response = {"id": request_id, "error": f"{type(error).__name__}: {error}"}
    print(json.dumps(response, ensure_ascii=False), file=output_stream, flush=True)


def serve() -> None:
    """Support one-shot JSON input and persistent id-tagged JSON lines."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Keep protocol output isolated so third-party library logs cannot corrupt JSON lines.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    first_line = sys.stdin.readline()
    while first_line and not first_line.strip():
        first_line = sys.stdin.readline()
    if not first_line:
        return
    first_request = json.loads(first_line)
    if "id" not in first_request:
        print(
            json.dumps(
                extract_representative_words(first_request.get("words")),
                ensure_ascii=False,
            ),
            file=protocol_out,
            flush=True,
        )
        return

    _write_worker_response(first_request, protocol_out)
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        if not line.strip():
            continue
        try:
            _write_worker_response(json.loads(line), protocol_out)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"id": None, "error": str(error)}), file=protocol_out, flush=True)


if __name__ == "__main__":
    try:
        serve()
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
