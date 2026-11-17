from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    bot_token: str
    stockfish_path: str | None
    database_path: Path
    analysis_depth: int
    analysis_time: float
    max_concurrent_analysis: int
    multipv: int
    brilliant_threshold: int
    min_sacrifice_cp: int
    max_eval_loss_cp: int
    min_resulting_eval_cp: int
    max_pgn_plies: int
    max_upload_mb: int
    min_recognition_confidence: float
    board_recognizer: str | None
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        stockfish_path = os.getenv("STOCKFISH_PATH", "").strip() or shutil.which("stockfish")
        recognizer = os.getenv("BOARD_RECOGNIZER", "").strip() or "bot.services.fenshot_model:create_model"
        settings = cls(
            bot_token=os.getenv("BOT_TOKEN", "").strip(),
            stockfish_path=stockfish_path,
            database_path=Path(os.getenv("DATABASE_PATH", "./data/bot.db")).expanduser(),
            analysis_depth=_integer("ANALYSIS_DEPTH", 18),
            analysis_time=_number("ANALYSIS_TIME", 2.0),
            max_concurrent_analysis=_integer("MAX_CONCURRENT_ANALYSIS", 1),
            multipv=_integer("MULTIPV", 3),
            brilliant_threshold=_integer("BRILLIANT_THRESHOLD", 75),
            min_sacrifice_cp=_integer("MIN_SACRIFICE_CP", 100),
            max_eval_loss_cp=_integer("MAX_EVAL_LOSS_CP", 25),
            min_resulting_eval_cp=_integer("MIN_RESULTING_EVAL_CP", -100),
            max_pgn_plies=_integer("MAX_PGN_PLIES", 120),
            max_upload_mb=_integer("MAX_UPLOAD_MB", 10),
            min_recognition_confidence=_number("MIN_RECOGNITION_CONFIDENCE", 0.70),
            board_recognizer=recognizer,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.analysis_depth < 1:
            raise ValueError("ANALYSIS_DEPTH must be at least 1")
        if self.analysis_time <= 0:
            raise ValueError("ANALYSIS_TIME must be greater than 0")
        if self.max_concurrent_analysis < 1:
            raise ValueError("MAX_CONCURRENT_ANALYSIS must be at least 1")
        if self.multipv < 2:
            raise ValueError("MULTIPV must be at least 2")
        if not 0 <= self.brilliant_threshold <= 100:
            raise ValueError("BRILLIANT_THRESHOLD must be between 0 and 100")
        if self.min_sacrifice_cp < 0 or self.max_eval_loss_cp < 0:
            raise ValueError("Sacrifice and evaluation thresholds cannot be negative")
        if self.max_pgn_plies < 1 or self.max_upload_mb < 1:
            raise ValueError("MAX_PGN_PLIES and MAX_UPLOAD_MB must be at least 1")
        if not 0.0 <= self.min_recognition_confidence <= 1.0:
            raise ValueError("MIN_RECOGNITION_CONFIDENCE must be between 0 and 1")
