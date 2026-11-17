import shutil
import unittest
from pathlib import Path

import chess

from bot.services.analysis_service import AnalysisService
from bot.services.board_recognition import BoardRecognitionService
from bot.services.engine import EnginePool
from bot.services.pgn import parse_pgn_games
from tests.helpers import settings

LOCAL_STOCKFISH = Path(__file__).resolve().parents[1] / ".tools/stockfish/stockfish-linux-x86-64-universal"
STOCKFISH = shutil.which("stockfish") or (str(LOCAL_STOCKFISH) if LOCAL_STOCKFISH.exists() else None)


@unittest.skipUnless(STOCKFISH, "Stockfish executable is not installed")
class StockfishIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_stockfish_returns_legal_principal_variation(self):
        engine = EnginePool(STOCKFISH, depth=8, time_limit=0.5, size=1)
        try:
            await engine.start()
            lines = await engine.analyse(chess.Board(), multipv=2)
            self.assertEqual(len(lines), 2)
            for line in lines:
                self.assertTrue(line["pv"])
                self.assertIn(line["pv"][0], chess.Board().legal_moves)
        finally:
            await engine.close()

    async def test_fen_and_short_pgn_flow_through_detector(self):
        config = settings(
            stockfish_path=STOCKFISH,
            analysis_depth=8,
            analysis_time=0.5,
        )
        engine = EnginePool(STOCKFISH, depth=8, time_limit=0.5, size=1)
        await engine.start()
        try:
            service = AnalysisService(
                engine,
                config,
                BoardRecognitionService(None, 0.9, 10 * 1024 * 1024),
            )
            position_hits = await service.analyze_position(chess.Board())
            game = parse_pgn_games("1. e4 e5 2. Nf3 Nc6 1/2-1/2")[0]
            pgn_hits, truncated = await service.analyze_game(game)
            self.assertFalse(truncated)
            opening = parse_pgn_games("1. e4 *")[0]
            opening_hits, _ = await service.analyze_game(opening)
            self.assertEqual(opening_hits, [])
            self.assertTrue(engine.is_available)
            for hit in [*position_hits, *pgn_hits]:
                self.assertTrue(hit.assessment.qualifies)
                self.assertIn(hit.assessment.move, hit.board_before.legal_moves)
        finally:
            await engine.close()


if __name__ == "__main__":
    unittest.main()
