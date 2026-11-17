from pathlib import Path

from bot.core.config import Settings


def settings(**overrides) -> Settings:
    values = {
        "bot_token": "",
        "stockfish_path": None,
        "database_path": Path("./data/test.db"),
        "analysis_depth": 12,
        "analysis_time": 0.5,
        "max_concurrent_analysis": 1,
        "multipv": 3,
        "brilliant_threshold": 75,
        "min_sacrifice_cp": 100,
        "max_eval_loss_cp": 25,
        "min_resulting_eval_cp": -100,
        "max_pgn_plies": 120,
        "max_upload_mb": 10,
        "min_recognition_confidence": 0.7,
        "board_recognizer": None,
        "log_level": "INFO",
    }
    values.update(overrides)
    return Settings(**values)
