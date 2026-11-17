import unittest

import chess

from bot.services.analysis_service import AnalysisService
from bot.services.pgn import parse_pgn_games
from tests.helpers import settings


class AnalysisServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_pgn_analysis_only_checks_selected_side(self):
        game = parse_pgn_games("1. e4 e5 2. Nf3 Nc6 *")[0]

        for side in (chess.WHITE, chess.BLACK):
            analyzed_turns = []
            service = AnalysisService(object(), settings(), None)

            async def record_turn(board, move):
                analyzed_turns.append(board.turn)
                return None

            service.detector.analyze_played_move = record_turn
            hits, truncated = await service.analyze_game(game, side=side)

            self.assertEqual(analyzed_turns, [side, side])
            self.assertEqual(hits, [])
            self.assertFalse(truncated)


if __name__ == "__main__":
    unittest.main()
