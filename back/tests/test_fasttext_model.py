from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import hdbscan as hdbscan_module

MODEL_PATH = Path(__file__).resolve().parents[1] / "fasttext" / "model.py"
SPEC = importlib.util.spec_from_file_location("fasttext_model", MODEL_PATH)
MODEL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODEL
SPEC.loader.exec_module(MODEL)


class RepresentativeWordsTest(unittest.TestCase):
    def test_extracts_cluster_center_word_and_ignores_noise(self) -> None:
        class FakeTokenizer:
            def __call__(self, words: list[str], **_kwargs: object) -> dict:
                return {
                    "words": words,
                    "attention_mask": torch.ones((len(words), 1), dtype=torch.long),
                }

        class FakeModel:
            def __call__(self, words: list[str], **_kwargs: object) -> types.SimpleNamespace:
                if words != ["first", "second", "noise"]:
                    raise AssertionError(f"model received unexpected words: {words}")
                vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
                return types.SimpleNamespace(last_hidden_state=vectors.unsqueeze(1))

            def eval(self) -> "FakeModel":
                return self

        class FakeClusterer:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def fit_predict(self, _vectors: np.ndarray) -> np.ndarray:
                return np.array([0, 0, -1])

        with (
            patch.object(MODEL, "_get_model", return_value=(FakeModel(), FakeTokenizer())),
            patch.object(hdbscan_module, "HDBSCAN", FakeClusterer),
        ):
            result = MODEL.extract_representative_words(
                [" first ", "first", "second", "noise"]
            )

        self.assertEqual(result, ["first"])


if __name__ == "__main__":
    unittest.main()
