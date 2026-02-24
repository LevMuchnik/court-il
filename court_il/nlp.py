"""HuggingFace / Legal-HeBERT integration."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from tqdm import tqdm

from court_il.utils import require_extra

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "avichai-test/Legal-HeBERT"


class LegalEmbedder:
    """Document embedder using Legal-HeBERT or any compatible HuggingFace model.

    Implements chunking for documents longer than max_length tokens.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        device: str | None = None,
        max_length: int = 512,
        pooling: str = "mean",
        stride: int = 128,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.stride = stride
        self._model: Any = None
        self._tokenizer: Any = None

        if device is None:
            self._device = self._detect_device()
        else:
            self._device = device

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _load_model(self) -> None:
        """Lazy load model and tokenizer."""
        if self._model is not None:
            return

        require_extra("transformers", "nlp")
        require_extra("torch", "nlp")

        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    def embed(self, text: str) -> np.ndarray:
        """Embed a single document. Returns a 1-D numpy array."""
        self._load_model()
        return self._chunk_and_embed(text)

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress: bool = True,
    ) -> np.ndarray:
        """Embed a batch of documents. Returns shape (N, dim)."""
        self._load_model()

        results = []
        iterator = range(0, len(texts), batch_size)
        if progress:
            iterator = tqdm(iterator, desc="Embedding", total=len(range(0, len(texts), batch_size)))

        for i in iterator:
            batch = texts[i : i + batch_size]
            batch_embeddings = [self._chunk_and_embed(text) for text in batch]
            results.extend(batch_embeddings)

        return np.stack(results)

    def _chunk_and_embed(self, text: str) -> np.ndarray:
        """Embed a document with overlapping chunks for long texts."""
        import torch

        tokens = self._tokenizer(text, return_tensors="pt", truncation=False, padding=False)
        input_ids = tokens["input_ids"][0]
        n_tokens = len(input_ids)

        if n_tokens <= self.max_length:
            return self._embed_tokens(text)

        # Chunk with overlap
        chunks = []
        start = 0
        while start < n_tokens:
            end = min(start + self.max_length, n_tokens)
            chunk_ids = input_ids[start:end]
            chunks.append(chunk_ids)
            if end >= n_tokens:
                break
            start += self.max_length - self.stride

        # Embed each chunk
        embeddings = []
        for chunk_ids in chunks:
            chunk_input = {"input_ids": chunk_ids.unsqueeze(0).to(self._device)}
            if "attention_mask" in tokens:
                chunk_input["attention_mask"] = torch.ones_like(chunk_ids).unsqueeze(0).to(
                    self._device
                )
            with torch.no_grad():
                output = self._model(**chunk_input)
            hidden = output.last_hidden_state[0]
            if self.pooling == "mean":
                embeddings.append(hidden.mean(dim=0).cpu().numpy())
            else:
                embeddings.append(hidden[0].cpu().numpy())  # CLS

        # Average chunk embeddings
        return np.mean(embeddings, axis=0)

    def _embed_tokens(self, text: str) -> np.ndarray:
        """Embed a short text that fits within max_length."""
        import torch

        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            output = self._model(**inputs)

        hidden = output.last_hidden_state[0]
        if self.pooling == "mean":
            return hidden.mean(dim=0).cpu().numpy()
        return hidden[0].cpu().numpy()  # CLS


class LegalNER:
    """Named Entity Recognition using a HuggingFace token classification model."""

    def __init__(self, model_name: str = "avichai-test/Legal-HeBERT-NER"):
        self.model_name = model_name
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        require_extra("transformers", "nlp")
        from transformers import pipeline

        self._pipeline = pipeline(
            "token-classification",
            model=self.model_name,
            aggregation_strategy="simple",
        )

    def extract(self, text: str) -> list[dict[str, Any]]:
        """Extract named entities from text."""
        self._load()
        results = self._pipeline(text)
        return [
            {
                "entity_type": r["entity_group"],
                "text": r["word"],
                "start_offset": r["start"],
                "end_offset": r["end"],
                "confidence": float(r["score"]),
            }
            for r in results
        ]

    def extract_batch(self, texts: list[str]) -> list[list[dict[str, Any]]]:
        """Extract entities from multiple texts."""
        self._load()
        return [self.extract(text) for text in texts]


class LegalClassifier:
    """Text classification using a HuggingFace model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        require_extra("transformers", "nlp")
        from transformers import pipeline

        self._pipeline = pipeline("text-classification", model=self.model_name)

    def predict(self, text: str) -> dict[str, Any]:
        """Predict label for a single text."""
        self._load()
        results = self._pipeline(text, truncation=True)
        return results[0] if results else {}

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict labels for multiple texts."""
        self._load()
        return [self.predict(text) for text in texts]
