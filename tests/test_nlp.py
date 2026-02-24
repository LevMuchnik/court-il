"""Tests for court_il.nlp (all tests mock transformers + torch)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from court_il.nlp import LegalClassifier, LegalEmbedder, LegalNER


class TestLegalEmbedder:
    def test_lazy_load(self):
        embedder = LegalEmbedder()
        assert embedder._model is None
        assert embedder._tokenizer is None

    def test_device_auto_detect(self):
        embedder = LegalEmbedder()
        assert embedder._device in ("cpu", "cuda")

    def test_explicit_device(self):
        embedder = LegalEmbedder(device="cpu")
        assert embedder._device == "cpu"

    @patch("court_il.nlp.LegalEmbedder._load_model")
    @patch("court_il.nlp.LegalEmbedder._chunk_and_embed")
    def test_embed_calls_chunk(self, mock_chunk, mock_load):
        mock_chunk.return_value = np.zeros(768)
        embedder = LegalEmbedder()
        result = embedder.embed("test text")
        mock_load.assert_called_once()
        mock_chunk.assert_called_once_with("test text")
        assert result.shape == (768,)

    @patch("court_il.nlp.LegalEmbedder._load_model")
    @patch("court_il.nlp.LegalEmbedder._chunk_and_embed")
    def test_embed_batch_shape(self, mock_chunk, mock_load):
        mock_chunk.return_value = np.zeros(768)
        embedder = LegalEmbedder()
        result = embedder.embed_batch(["text1", "text2", "text3"], progress=False)
        assert result.shape == (3, 768)

    def test_default_model_name(self):
        embedder = LegalEmbedder()
        assert embedder.model_name == "avichai-test/Legal-HeBERT"

    def test_custom_model_name(self):
        embedder = LegalEmbedder(model_name="custom/model")
        assert embedder.model_name == "custom/model"


class TestLegalNER:
    def test_lazy_load(self):
        ner = LegalNER()
        assert ner._pipeline is None

    @patch("court_il.nlp.LegalNER._load")
    def test_extract(self, mock_load):
        ner = LegalNER()
        ner._pipeline = MagicMock(return_value=[
            {
                "entity_group": "PER",
                "word": "חנן מלצר",
                "start": 0,
                "end": 9,
                "score": 0.95,
            }
        ])
        result = ner.extract("חנן מלצר שופט")
        assert len(result) == 1
        assert result[0]["entity_type"] == "PER"
        assert result[0]["text"] == "חנן מלצר"
        assert result[0]["confidence"] == pytest.approx(0.95)


class TestLegalClassifier:
    def test_lazy_load(self):
        clf = LegalClassifier(model_name="test/model")
        assert clf._pipeline is None

    @patch("court_il.nlp.LegalClassifier._load")
    def test_predict(self, mock_load):
        clf = LegalClassifier(model_name="test/model")
        clf._pipeline = MagicMock(return_value=[{"label": "criminal", "score": 0.9}])
        result = clf.predict("test text")
        assert result["label"] == "criminal"
