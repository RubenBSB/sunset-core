"""Multimodal embedding with EmbeddingGemma 2, run in the process.

Sibling of :class:`~sunset.services.retrieval.multimodal.MultimodalEmbeddingService`,
which calls a hosted model. This one loads the open weights itself, so nothing
leaves the machine and there is no per-call bill: it wants a few gigabytes of
memory and is slow to start, which makes it a worker's tool, not an API's.

Text, pictures and sound land in the same 768-d space, so a query written in
words is compared directly (cosine, the vectors are normalised) with a
photo, a video frame or ten seconds of music. Embedding only: storing and
searching the vectors stays in the consuming project.

Needs the ``gemma`` extra (``sentence-transformers``, ``torch``).
"""

import logging
import threading
from typing import TYPE_CHECKING, Any, List, Sequence

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "google/embeddinggemma-2"
EMBEDDING_DIMENSIONS = 768
# What the model's audio tower listens at.
AUDIO_SAMPLE_RATE = 16000
BATCH = 4


class GemmaEmbeddingService:
    """Text, picture and sound embeddings from one local model.

    The weights load on first use and are shared by the process; ``towers``
    leaves out the parts a caller never uses (a service that only embeds
    search queries loads ``("text",)`` and starts much faster).
    """

    _models: dict = {}
    _lock = threading.Lock()

    def __init__(
        self,
        towers: Sequence[str] = ("text", "vision", "audio"),
        model: str = EMBEDDING_MODEL,
    ):
        self.model_name = model
        self.towers = tuple(sorted(towers))

    def _model(self) -> Any:
        key = (self.model_name, self.towers)
        with self._lock:
            if key not in self._models:
                import torch
                from sentence_transformers import SentenceTransformer

                skipped = {
                    f"{tower}_config": None
                    for tower in ("vision", "audio")
                    if tower not in self.towers
                }
                logger.info("Loading %s %s", self.model_name, self.towers)
                self._models[key] = SentenceTransformer(
                    self.model_name,
                    model_kwargs={"torch_dtype": torch.float32},
                    config_kwargs=skipped or None,
                )
            return self._models[key]

    def _encode(self, items: list, **kwargs: Any) -> List[List[float]]:
        model = self._model()
        out: List[List[float]] = []
        for i in range(0, len(items), BATCH):
            vectors = model.encode(
                items[i : i + BATCH], normalize_embeddings=True, **kwargs
            )
            out.extend(v.tolist() for v in vectors)
        return out

    def embed_queries(self, texts: Sequence[str]) -> List[List[float]]:
        """Search queries, as typed: compared with pictures and sound."""
        return self._encode(list(texts), prompt_name="SearchQuery")

    def embed_images(self, images: Sequence["Image"]) -> List[List[float]]:
        """Pictures (PIL images, RGB)."""
        return self._encode([image.convert("RGB") for image in images])

    def embed_audio(self, windows: Sequence["np.ndarray"]) -> List[List[float]]:
        """Stretches of sound: mono float32 arrays at ``AUDIO_SAMPLE_RATE``,
        about ten seconds each."""
        return self._encode(
            [
                {"audio": {"array": window, "sampling_rate": AUDIO_SAMPLE_RATE}}
                for window in windows
            ]
        )
