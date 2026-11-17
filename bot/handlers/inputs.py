from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from time import monotonic

import chess
import chess.pgn
from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from bot.core.context import AppContext
from bot.services.board_recognition import RecognitionError
from bot.services.engine import EngineUnavailable
from bot.services.pgn import PgnInputError, parse_fen, parse_pgn_games
from bot.services.report_generator import build_report, make_annotated_board, make_board_preview

router = Router(name="inputs")
logger = logging.getLogger(__name__)

_PGN_SELECTION_TTL_SECONDS = 15 * 60
_MAX_PENDING_PGN_SELECTIONS = 10
_MAX_PENDING_IMAGE_SELECTIONS = 10


@dataclass(slots=True)
class _PendingPgnSelection:
    requester_id: int
    chat_id: int
    games: list[chess.pgn.Game]
    expires_at: float


@dataclass(slots=True)
class _PendingImageSelection:
    requester_id: int
    chat_id: int
    board: chess.Board
    expires_at: float


_pending_pgn_selections: dict[str, _PendingPgnSelection] = {}
_pending_image_selections: dict[str, _PendingImageSelection] = {}


def _prune_pending_pgn_selections() -> None:
    now = monotonic()
    expired = [
        token
        for token, selection in _pending_pgn_selections.items()
        if selection.expires_at <= now
    ]
    for token in expired:
        _pending_pgn_selections.pop(token, None)


def _prune_pending_image_selections() -> None:
    now = monotonic()
    expired = [
        token
        for token, selection in _pending_image_selections.items()
        if selection.expires_at <= now
    ]
    for token in expired:
        _pending_image_selections.pop(token, None)


async def _ask_pgn_side(message: Message, games: list[chess.pgn.Game]) -> None:
    if message.from_user is None:
        await message.answer("Please send the PGN from a Telegram user account so I can apply your color choice.")
        return
    _prune_pending_pgn_selections()
    token = token_hex(8)
    _pending_pgn_selections[token] = _PendingPgnSelection(
        requester_id=message.from_user.id,
        chat_id=message.chat.id,
        games=games,
        expires_at=monotonic() + _PGN_SELECTION_TTL_SECONDS,
    )
    while len(_pending_pgn_selections) > _MAX_PENDING_PGN_SELECTIONS:
        oldest_token = next(iter(_pending_pgn_selections))
        _pending_pgn_selections.pop(oldest_token, None)

    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="White", callback_data=f"pgn:{token}:w"),
                InlineKeyboardButton(text="Black", callback_data=f"pgn:{token}:b"),
            ]
        ]
    )
    await message.answer("Which side's moves should I check in this PGN?", reply_markup=keyboard)


async def _ask_image_side(message: Message, board: chess.Board) -> None:
    if message.from_user is None:
        await message.answer("Please send the board image from a Telegram user account so I can apply your color choice.")
        return
    _prune_pending_image_selections()
    token = token_hex(8)
    _pending_image_selections[token] = _PendingImageSelection(
        requester_id=message.from_user.id,
        chat_id=message.chat.id,
        board=board.copy(stack=False),
        expires_at=monotonic() + _PGN_SELECTION_TTL_SECONDS,
    )
    while len(_pending_image_selections) > _MAX_PENDING_IMAGE_SELECTIONS:
        oldest_token = next(iter(_pending_image_selections))
        _pending_image_selections.pop(oldest_token, None)

    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="White", callback_data=f"image:{token}:w"),
                InlineKeyboardButton(text="Black", callback_data=f"image:{token}:b"),
            ]
        ]
    )
    preview = make_board_preview(board)
    await message.answer_document(
        BufferedInputFile(preview, filename="recognized-board.svg"),
        caption="I read this board (White at the bottom). Check the position, then choose whose turn it is:",
        reply_markup=keyboard,
    )


@router.callback_query(F.data.startswith("pgn:"))
async def pgn_side_selected(callback: CallbackQuery, app: AppContext) -> None:
    data = callback.data or ""
    try:
        _, token, side_code = data.split(":", 2)
    except ValueError:
        await callback.answer("That selection is invalid. Please send the PGN again.", show_alert=True)
        return

    _prune_pending_pgn_selections()
    selection = _pending_pgn_selections.get(token)
    if selection is None or side_code not in {"w", "b"}:
        await callback.answer("That PGN selection expired. Please send the PGN again.", show_alert=True)
        return
    if callback.from_user.id != selection.requester_id:
        await callback.answer("Only the person who sent this PGN can choose a side.", show_alert=True)
        return
    if not isinstance(callback.message, Message) or callback.message.chat.id != selection.chat_id:
        await callback.answer("This PGN selection is no longer available.", show_alert=True)
        return

    _pending_pgn_selections.pop(token, None)
    try:
        await callback.message.edit_reply_markup(reply_markup=None)
    except TelegramAPIError:
        logger.debug("Could not remove the selected PGN keyboard", exc_info=True)

    side = chess.WHITE if side_code == "w" else chess.BLACK
    side_name = "White" if side == chess.WHITE else "Black"
    await callback.answer()
    await callback.message.answer(f"Checking {side_name}'s moves…")
    await _analyze_games(callback.message, selection.games, app, side)


@router.callback_query(F.data.startswith("image:"))
async def image_side_selected(callback: CallbackQuery, app: AppContext) -> None:
    data = callback.data or ""
    try:
        _, token, side_code = data.split(":", 2)
    except ValueError:
        await callback.answer("That selection is invalid. Please send the image again.", show_alert=True)
        return

    _prune_pending_image_selections()
    selection = _pending_image_selections.get(token)
    if selection is None or side_code not in {"w", "b"}:
        await callback.answer("That board selection expired. Please send the image again.", show_alert=True)
        return
    if callback.from_user.id != selection.requester_id:
        await callback.answer("Only the person who sent this board can choose a side.", show_alert=True)
        return
    if not isinstance(callback.message, Message) or callback.message.chat.id != selection.chat_id:
        await callback.answer("This board selection is no longer available.", show_alert=True)
        return

    side = chess.WHITE if side_code == "w" else chess.BLACK
    board = selection.board.copy(stack=False)
    board.turn = side
    if not board.is_valid():
        await callback.answer(
            "That choice makes the detected board an invalid chess position. Try the other color or resend a clearer image.",
            show_alert=True,
        )
        return
    if board.is_game_over(claim_draw=False):
        await callback.answer("There are no legal moves for that color in the detected position.", show_alert=True)
        return

    _pending_image_selections.pop(token, None)
    try:
        await callback.message.edit_reply_markup(reply_markup=None)
    except TelegramAPIError:
        logger.debug("Could not remove the selected image keyboard", exc_info=True)

    side_name = "White" if side == chess.WHITE else "Black"
    await callback.answer()
    await callback.message.answer(f"Checking {side_name}'s moves…")
    await _analyze_position(callback.message, board, app)


async def _download(bot: Bot, downloadable: object, file_size: int | None, app: AppContext) -> bytes:
    max_bytes = app.settings.max_upload_mb * 1024 * 1024
    if file_size is not None and file_size > max_bytes:
        raise ValueError(f"Files must be no larger than {app.settings.max_upload_mb} MB.")
    buffer = BytesIO()
    await bot.download(downloadable, destination=buffer)
    payload = buffer.getvalue()
    if len(payload) > max_bytes:
        raise ValueError(f"Files must be no larger than {app.settings.max_upload_mb} MB.")
    return payload


async def _deliver_hit(message: Message, hit, app: AppContext) -> bool:
    if not await app.notifications.reserve(hit.report_key):
        return False
    report_sent = False
    try:
        report = build_report(
            hit.board_before,
            hit.assessment,
            played=hit.played,
            engine_name=app.engine.name,
            depth=app.settings.analysis_depth,
        )
        svg = make_annotated_board(hit.board_before, hit.assessment.move)
        if len(report) <= 950:
            await message.answer_document(
                BufferedInputFile(svg, filename="brilliant-move.svg"),
                caption=report,
            )
            report_sent = True
        else:
            await message.answer(report)
            report_sent = True
            await message.answer_document(
                BufferedInputFile(svg, filename="brilliant-move.svg"),
                caption="Annotated position after the candidate move.",
            )
        await app.notifications.mark_sent(hit.report_key)
        return True
    except asyncio.CancelledError:
        if report_sent:
            await app.notifications.mark_sent(hit.report_key)
        else:
            await app.notifications.release(hit.report_key)
        raise
    except Exception:
        if report_sent:
            # The report text was delivered. Keep the deduplication record even
            # if Telegram rejects the optional SVG attachment.
            await app.notifications.mark_sent(hit.report_key)
            logger.exception("Could not deliver the annotated board")
            return True
        else:
            await app.notifications.release(hit.report_key)
            raise


async def _analyze_games(
    message: Message,
    games: list[chess.pgn.Game],
    app: AppContext,
    side: chess.Color,
) -> None:
    try:
        for game in games:
            hits, truncated = await app.analysis.analyze_game(game, side=side)
            for hit in hits:
                await _deliver_hit(message, hit, app)
            if truncated:
                logger.info("PGN analysis reached MAX_PGN_PLIES")
    except EngineUnavailable:
        await message.answer(
            "Chess analysis is unavailable because Stockfish is not running. "
            "Install Stockfish or set STOCKFISH_PATH, then retry."
        )
    except Exception:
        logger.exception("PGN analysis failed")
        await message.answer("I couldn't complete that PGN analysis. Please check the file and try again.")


async def _analyze_position(message: Message, board: chess.Board, app: AppContext) -> None:
    try:
        hits = await app.analysis.analyze_position(board)
        delivered = False
        for hit in hits:
            delivered = await _deliver_hit(message, hit, app) or delivered
        if not hits:
            side_name = "White" if board.turn == chess.WHITE else "Black"
            await message.answer(f"I didn't find a qualifying brilliant-move candidate for {side_name} in this position.")
        elif not delivered:
            await message.answer("I've already sent the qualifying candidate for this position.")
    except EngineUnavailable:
        await message.answer(
            "Chess analysis is unavailable because Stockfish is not running. "
            "Install Stockfish or set STOCKFISH_PATH, then retry."
        )
    except Exception:
        logger.exception("Position analysis failed")
        await message.answer("I couldn't complete that position analysis. Please check the FEN and try again.")


async def _recognize_image(message: Message, data: bytes, app: AppContext) -> None:
    try:
        recognized = await app.analysis.recognizer.recognize(data)
        await _ask_image_side(message, recognized.board)
    except (RecognitionError, EngineUnavailable) as exc:
        await message.answer(str(exc))
    except Exception:
        logger.exception("Screenshot analysis failed")
        await message.answer("I couldn't complete that screenshot analysis. Please send a clearer board image or FEN.")


@router.message(F.photo)
async def photo_input(message: Message, bot: Bot, app: AppContext) -> None:
    try:
        photo = message.photo[-1]
        data = await _download(bot, photo, photo.file_size, app)
        await _recognize_image(message, data, app)
    except ValueError as exc:
        await message.answer(str(exc))
    except Exception:
        logger.exception("Could not download a Telegram photo")
        await message.answer("I couldn't download that image. Please try sending it again.")


@router.message(F.document)
async def document_input(message: Message, bot: Bot, app: AppContext) -> None:
    document = message.document
    if document is None:
        return
    name = (document.file_name or "").lower()
    mime = (document.mime_type or "").lower()
    try:
        data = await _download(bot, document, document.file_size, app)
    except ValueError as exc:
        await message.answer(str(exc))
        return
    except Exception:
        logger.exception("Could not download a Telegram document")
        await message.answer("I couldn't download that file. Please try sending it again.")
        return

    if name.endswith((".pgn", ".txt")) or "chess-pgn" in mime:
        try:
            text = data.decode("utf-8-sig")
            games = await asyncio.to_thread(parse_pgn_games, text)
        except UnicodeDecodeError:
            await message.answer("The PGN file must be UTF-8 text.")
            return
        except PgnInputError as exc:
            await message.answer(str(exc))
            return
        await _ask_pgn_side(message, games)
        return

    if mime.startswith("image/") or Path(name).suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        await _recognize_image(message, data, app)
        return

    await message.answer("Please send a PGN, a FEN as text, or a PNG, JPEG, or WebP chessboard image.")


@router.message(F.text)
async def text_input(message: Message, app: AppContext) -> None:
    text = (message.text or "").strip()
    if not text:
        return
    if len(text.encode("utf-8")) > min(app.settings.max_upload_mb * 1024 * 1024, 1_000_000):
        await message.answer("Text inputs must be no larger than 1 MB.")
        return
    fields = text.split()
    looks_like_fen = len(fields) >= 4 and "/" in fields[0] and fields[1] in {"w", "b"}
    if looks_like_fen:
        try:
            board = parse_fen(text)
        except PgnInputError as exc:
            await message.answer(str(exc))
            return
        await _analyze_position(message, board, app)
        return
    try:
        games = await asyncio.to_thread(parse_pgn_games, text)
    except PgnInputError:
        await message.answer("Send a valid PGN game or a six-field FEN position. Use /help for examples.")
        return
    await _ask_pgn_side(message, games)
