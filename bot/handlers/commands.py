from aiogram import Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from bot.core.context import AppContext

router = Router(name="commands")


@router.message(CommandStart())
async def start_command(message: Message) -> None:
    await message.answer(
        "Send a PGN game, a FEN position, or a chessboard screenshot. "
        "For a PGN, choose White or Black when I ask. I only report qualifying candidates.\n\n"
        "Use /help to see input examples and /status to check the engine."
    )


@router.message(Command("help"))
async def help_command(message: Message) -> None:
    await message.answer(
        "Supported inputs\n"
        "• PGN text or a .pgn file: choose White or Black, then I check that side's played moves.\n"
        "• FEN text: analyzes legal moves for the side to move; it cannot establish which move was played.\n"
        "• PNG, JPEG, or WebP screenshot: I read the board locally, then ask whether White or Black is to move.\n\n"
        "Commands: /start, /help, /analyze, /status, /settings.\n"
        "No analysis message is sent when no candidate passes the configured checks."
    )


@router.message(Command("analyze"))
async def analyze_command(message: Message) -> None:
    await message.answer(
        "Send a complete PGN game and choose White or Black to check that side's played moves. "
        "For a single position, send its FEN; "
        "the bot will suggest candidate moves without claiming any was played. For a screenshot, "
        "choose White or Black after I read the board."
    )


@router.message(Command("status"))
async def status_command(message: Message, app: AppContext) -> None:
    engine_status = f"ready ({app.engine.name})" if app.engine.is_available else "unavailable"
    recognition = "configured" if app.analysis.recognizer.is_configured else "not configured"
    await message.answer(
        f"Bot: online\nEngine: {engine_status}\nScreenshot recognition: {recognition}"
    )


@router.message(Command("settings"))
async def settings_command(message: Message, app: AppContext) -> None:
    settings = app.settings
    await message.answer(
        "Analysis settings\n"
        f"Depth limit: {settings.analysis_depth}\n"
        f"Time limit per search: {settings.analysis_time:g}s\n"
        f"MultiPV: {settings.multipv}\n"
        f"Concurrent engine processes: {settings.max_concurrent_analysis}\n"
        f"Brilliant evidence threshold: {settings.brilliant_threshold}/100\n"
        f"Minimum material sacrifice: {settings.min_sacrifice_cp} cp\n"
        f"Maximum loss from best line: {settings.max_eval_loss_cp} cp"
    )
