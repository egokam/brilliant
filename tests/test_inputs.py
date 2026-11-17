import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import chess
from PIL import Image
from aiogram.types import Message

from bot.handlers.inputs import (
    _PendingImageSelection,
    _ask_image_side,
    _pending_image_selections,
    image_side_selected,
)

from bot.services.board_recognition import BoardRecognitionService, RecognitionError, validate_image
from bot.services.pgn import PgnInputError, game_fingerprint, parse_fen, parse_pgn_games


class InputTests(unittest.IsolatedAsyncioTestCase):
    def test_valid_pgn_is_parsed_and_fingerprinted(self):
        game = parse_pgn_games("1. e4 e5 2. Nf3 Nc6 1-0")[0]
        self.assertEqual(len(list(game.mainline_moves())), 4)
        self.assertEqual(game_fingerprint(game), game_fingerprint(game))

    def test_pgn_limit_is_reported_instead_of_ignoring_extra_games(self):
        with self.assertRaisesRegex(PgnInputError, "at most 1"):
            parse_pgn_games("1. e4 *\n\n1. d4 *", max_games=1)

    def test_invalid_pgn_move_is_rejected(self):
        with self.assertRaises(PgnInputError):
            parse_pgn_games("1. e5 1-0")

    def test_fen_must_describe_a_valid_position(self):
        board = parse_fen(chess.STARTING_FEN)
        self.assertEqual(board.fen(), chess.STARTING_FEN)
        with self.assertRaises(PgnInputError):
            parse_fen("not a fen")

    def test_image_validation_accepts_png_and_rejects_bad_bytes(self):
        stream = BytesIO()
        Image.new("RGB", (300, 300), "white").save(stream, format="PNG")
        image = validate_image(stream.getvalue(), 1024 * 1024)
        self.assertEqual(image.size, (300, 300))
        with self.assertRaises(RecognitionError):
            validate_image(b"not an image", 1024 * 1024)

    def test_missing_recognizer_is_reported_instead_of_guessing_a_board(self):
        service = BoardRecognitionService(None, 0.9, 1024 * 1024)
        with self.assertRaisesRegex(RecognitionError, "not configured"):
            service._load_model()

    async def test_image_recognition_asks_for_white_or_black(self):
        message = MagicMock()
        message.from_user = SimpleNamespace(id=11)
        message.chat = SimpleNamespace(id=22)
        message.answer_document = AsyncMock()

        await _ask_image_side(message, chess.Board())

        document = message.answer_document.await_args
        keyboard = document.kwargs["reply_markup"]
        self.assertEqual(document.args[0].filename, "recognized-board.svg")
        self.assertTrue(document.args[0].data.startswith(b"<?xml") or document.args[0].data.startswith(b"<svg"))
        self.assertIn("Check the position", document.kwargs["caption"])
        self.assertEqual([button.text for button in keyboard.inline_keyboard[0]], ["White", "Black"])
        for button in keyboard.inline_keyboard[0]:
            self.assertTrue(button.callback_data.startswith("image:"))
            _pending_image_selections.pop(button.callback_data.split(":")[1], None)

    async def test_image_side_button_sets_turn_then_analyzes_position(self):
        token = "test-image-token"
        _pending_image_selections[token] = _PendingImageSelection(
            requester_id=11,
            chat_id=22,
            board=chess.Board(),
            expires_at=10**12,
        )
        message = MagicMock(spec=Message)
        message.chat = SimpleNamespace(id=22)
        message.edit_reply_markup = AsyncMock()
        message.answer = AsyncMock()
        analysis = SimpleNamespace(analyze_position=AsyncMock(return_value=[]))
        callback = SimpleNamespace(
            data=f"image:{token}:b",
            from_user=SimpleNamespace(id=11),
            message=message,
            answer=AsyncMock(),
        )
        try:
            await image_side_selected(callback, SimpleNamespace(analysis=analysis))
        finally:
            _pending_image_selections.pop(token, None)

        analyzed_board = analysis.analyze_position.await_args.args[0]
        self.assertEqual(analyzed_board.turn, chess.BLACK)
        callback.answer.assert_awaited_once()
        self.assertTrue(any("didn't find a qualifying" in call.args[0] for call in message.answer.await_args_list))


if __name__ == "__main__":
    unittest.main()
