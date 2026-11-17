from __future__ import annotations

import asyncio
import importlib
import inspect
from dataclasses import dataclass
from io import BytesIO
from typing import Protocol

import chess
from PIL import Image, ImageOps, UnidentifiedImageError


class RecognitionError(ValueError):
    pass


class BoardModel(Protocol):
    def recognize(self, image: Image.Image) -> tuple[str, float]:
        """Return a FEN and a confidence in [0, 1]."""


@dataclass(frozen=True, slots=True)
class RecognizedBoard:
    board: chess.Board
    confidence: float


def validate_image(data: bytes, max_bytes: int) -> Image.Image:
    if not data or len(data) > max_bytes:
        raise RecognitionError(f"The image must be non-empty and no larger than {max_bytes // (1024 * 1024)} MB.")
    try:
        with Image.open(BytesIO(data)) as probe:
            if probe.format not in {"PNG", "JPEG", "WEBP"}:
                raise RecognitionError("Supported screenshot formats are PNG, JPEG, and WebP.")
            width, height = probe.size
            if width < 200 or height < 200 or width > 6000 or height > 6000:
                raise RecognitionError("The screenshot dimensions must be between 200 and 6000 pixels per side.")
            probe.verify()
        with Image.open(BytesIO(data)) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except RecognitionError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise RecognitionError("I could not read that image. Please send a valid PNG, JPEG, or WebP screenshot.") from exc


class BoardRecognitionService:
    def __init__(self, factory_path: str | None, minimum_confidence: float, max_bytes: int) -> None:
        self.factory_path = factory_path
        self.minimum_confidence = minimum_confidence
        self.max_bytes = max_bytes
        self._model: BoardModel | None = None
        self._model_lock = asyncio.Lock()

    @property
    def is_configured(self) -> bool:
        return bool(self.factory_path)

    def _load_model(self) -> BoardModel:
        if not self.factory_path:
            raise RecognitionError(
                "Screenshot recognition is not configured yet. Send a PGN or FEN position for analysis."
            )
        if self._model is not None:
            return self._model
        try:
            module_name, factory_name = self.factory_path.split(":", 1)
            factory = getattr(importlib.import_module(module_name), factory_name)
            self._model = factory()
        except Exception as exc:
            raise RecognitionError(f"Could not load the configured board model: {exc}") from exc
        if not callable(getattr(self._model, "recognize", None)):
            raise RecognitionError("The configured board model must provide a recognize(image) method.")
        return self._model

    async def recognize(self, data: bytes) -> RecognizedBoard:
        image = await asyncio.to_thread(validate_image, data, self.max_bytes)
        async with self._model_lock:
            model = await asyncio.to_thread(self._load_model)
        result = await asyncio.to_thread(model.recognize, image)
        if inspect.isawaitable(result):
            result = await result
        try:
            fen, confidence = result
            confidence = float(confidence)
            board = chess.Board(str(fen))
        except (TypeError, ValueError) as exc:
            raise RecognitionError("The board model returned an invalid FEN or confidence value.") from exc
        if not 0.0 <= confidence <= 1.0:
            raise RecognitionError("The board model confidence must be between 0 and 1.")
        if confidence < self.minimum_confidence:
            raise RecognitionError(
                f"Board recognition confidence was {confidence:.0%}, below the configured "
                f"{self.minimum_confidence:.0%} threshold. Please send a clearer image or a FEN."
            )
        if (
            len(board.pieces(chess.KING, chess.WHITE)) != 1
            or len(board.pieces(chess.KING, chess.BLACK)) != 1
        ):
            raise RecognitionError("I couldn't identify one king per side. Please send a clearer board image or a FEN.")
        return RecognizedBoard(board=board, confidence=confidence)
