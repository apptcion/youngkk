from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "fasttext" / "model.py"
SPEC = importlib.util.spec_from_file_location("fasttext_model", MODEL_PATH)
MODEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)


class RepresentativeWordsTest(unittest.TestCase):
    def test_extracts_cluster_center_word_and_ignores_noise(self) -> None:
        class FakeSentenceTransformer:
            def __init__(self, _model_name: str) -> None:
                pass

            def encode(self, words: list[str], normalize_embeddings: bool) -> np.ndarray:
                if words != ["first", "second", "noise"] or not normalize_embeddings:
                    raise AssertionError("model received unexpected words or options")
                return np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])

        class FakeClusterer:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def fit_predict(self, _vectors: np.ndarray) -> np.ndarray:
                return np.array([0, 0, -1])

        sentence_transformers = types.ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = FakeSentenceTransformer
        hdbscan = types.ModuleType("hdbscan")
        hdbscan.HDBSCAN = FakeClusterer

        with patch.dict(
            sys.modules,
            {"sentence_transformers": sentence_transformers, "hdbscan": hdbscan},
        ):
            result = MODEL.extract_representative_words(
                [" first ", "first", "second", "noise"]
            )

        self.assertEqual(result, ["first"])


if __name__ == "__main__":
    unittest.main()
