"""검색어와 문서를 임베딩으로 바꾸는 서비스 모듈."""

from __future__ import annotations

from typing import Sequence

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    np = None

try:
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    SentenceTransformer = None


class EmbeddingService:
    """Thin wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _require_dependencies(self) -> None:
        if np is None or SentenceTransformer is None:
            raise RuntimeError(
                "Missing embedding dependencies. Install requirements.txt before running the app."
            )

    def _get_model(self) -> SentenceTransformer:
        self._require_dependencies()
        if self._model is None:
            # 모델은 실제 검색 시점까지 지연 로딩한다.
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_text(self, text: str) -> "np.ndarray":
        """Embed a single query string."""

        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> "np.ndarray":
        """Embed one or more texts as normalized float32 vectors."""

        self._require_dependencies()
        if not texts:
            raise ValueError("At least one text is required to build embeddings.")

        model = self._get_model()
        embeddings = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")
