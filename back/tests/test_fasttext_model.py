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

    def test_worker_warmup_and_stdout_isolation(self) -> None:
        import io
        import json

        def fake_get_model():
            print("noisy library log to stdout")
            return None, None

        fake_stdin = io.StringIO(
            '{"id": 1, "warmup": true}\n'
            '{"id": 2, "words": ["only-one"]}\n'
        )
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()

        with (
            patch.object(MODEL, "_get_model", side_effect=fake_get_model),
            patch.object(sys, "stdin", fake_stdin),
            patch.object(sys, "stdout", fake_stdout),
            patch.object(sys, "stderr", fake_stderr),
        ):
            MODEL.serve()

        lines = [json.loads(line) for line in fake_stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(lines, [
            {"id": 1, "result": []},
            {"id": 2, "result": []},
        ])
        self.assertIn("noisy library log to stdout", fake_stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
