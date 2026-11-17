from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher

from bot.core.config import Settings
from bot.core.context import AppContext
from bot.core.database import NotificationStore
from bot.handlers.commands import router as commands_router
from bot.handlers.inputs import router as inputs_router
from bot.services.analysis_service import AnalysisService
from bot.services.board_recognition import BoardRecognitionService
from bot.services.engine import EnginePool, EngineUnavailable


async def run() -> None:
    settings = Settings.from_env()
    if not settings.bot_token or settings.bot_token == "PASTE_TELEGRAM_BOT_TOKEN_HERE":
        raise RuntimeError("Set BOT_TOKEN in .env before starting the bot.")
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    engine = EnginePool(
        settings.stockfish_path,
        depth=settings.analysis_depth,
        time_limit=settings.analysis_time,
        size=settings.max_concurrent_analysis,
    )
    notifications = NotificationStore(settings.database_path)
    recognizer = BoardRecognitionService(
        settings.board_recognizer,
        settings.min_recognition_confidence,
        settings.max_upload_mb * 1024 * 1024,
    )
    analysis = AnalysisService(engine, settings, recognizer)
    app = AppContext(settings=settings, engine=engine, notifications=notifications, analysis=analysis)

    await notifications.initialize()
    try:
        await engine.start()
    except EngineUnavailable as exc:
        logger.error("Stockfish unavailable; the bot will start but cannot analyze games: %s", exc)

    bot = Bot(token=settings.bot_token)
    dispatcher = Dispatcher()
    dispatcher["app"] = app
    dispatcher.include_router(commands_router)
    dispatcher.include_router(inputs_router)
    try:
        await dispatcher.start_polling(bot, allowed_updates=dispatcher.resolve_used_update_types())
    finally:
        await engine.close()
        await bot.session.close()


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logging.getLogger(__name__).error("Bot startup failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
