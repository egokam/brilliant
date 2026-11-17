import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import chess
import chess.engine

from bot.services.brilliant_detector import (
    Assessment,
    BrilliantDetector,
    _forcing_line,
    offered_piece_value,
    score_evidence,
)
from bot.services.report_generator import build_report, make_annotated_board, san_variation
from tests.helpers import settings


class DetectionEvidenceTests(unittest.TestCase):
    def test_e4_does_not_count_a_later_pawn_trade_as_a_sacrifice(self):
        board = chess.Board()
        self.assertEqual(offered_piece_value(board, board.parse_san("e4")), 0)

    def test_forcing_line_is_replayed_from_after_the_candidate(self):
        board = chess.Board()
        moves = []
        for san in ("f3", "e5", "g4", "Qh4#"):
            move = board.parse_san(san)
            moves.append(move)
            board.push(move)
        self.assertTrue(_forcing_line(chess.Board(), tuple(moves)))

    def test_high_quality_sacrifice_can_clear_configured_threshold(self):
        score, qualifies = score_evidence(
            eval_loss_cp=5,
            score_cp=120,
            sacrifice_cp=320,
            alternative_margin_cp=80,
            forcing=True,
            settings=settings(),
        )
        self.assertEqual(score, 100)
        self.assertTrue(qualifies)

    def test_a_top_engine_move_without_sacrifice_is_not_brilliant(self):
        score, qualifies = score_evidence(
            eval_loss_cp=0,
            score_cp=150,
            sacrifice_cp=0,
            alternative_margin_cp=100,
            forcing=True,
            settings=settings(),
        )
        self.assertEqual(score, 0)
        self.assertFalse(qualifies)

    def test_quiet_sacrifice_needs_tactical_or_difficulty_evidence(self):
        score, qualifies = score_evidence(
            eval_loss_cp=0,
            score_cp=150,
            sacrifice_cp=150,
            alternative_margin_cp=0,
            forcing=False,
            settings=settings(),
        )
        self.assertGreaterEqual(score, 75)
        self.assertFalse(qualifies)

    def test_a_forced_only_legal_move_is_rejected(self):
        _, qualifies = score_evidence(
            eval_loss_cp=0,
            score_cp=150,
            sacrifice_cp=320,
            alternative_margin_cp=100,
            forcing=True,
            legal_move_count=1,
            settings=settings(),
        )
        self.assertFalse(qualifies)

    def test_pv_notation_is_legal_san(self):
        board = chess.Board()
        moves = []
        for san in ("e4", "e5", "Nf3"):
            move = board.parse_san(san)
            moves.append(move)
            board.push(move)
        starting_board = chess.Board()
        self.assertEqual(san_variation(starting_board, tuple(moves)), "1. e4 1... e5 2. Nf3")

    def test_report_does_not_claim_a_screenshot_candidate_was_played(self):
        board = chess.Board()
        move = board.parse_san("e4")
        response = chess.Move.from_uci("e7e5")
        assessment = Assessment(
            move=move,
            variation=(move, response),
            score_cp=120,
            best_score_cp=120,
            eval_loss_cp=0,
            sacrifice_cp=150,
            alternative_margin_cp=50,
            confidence_score=85,
            qualifies=True,
            alternative_move=board.parse_san("d4"),
            alternative_score_cp=70,
            alternative_variation=(board.parse_san("d4"),),
        )
        report = build_report(board, assessment, played=False, engine_name="Stockfish", depth=18)
        self.assertIn("not confirmed played", report)
        self.assertIn("1. e4 1... e5", report)
        self.assertIn("BEST ALTERNATIVE", report)
        self.assertIn(b"<svg", make_annotated_board(board, move)[:200])


class DetectionSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_position_rechecks_a_sacrifice_from_the_initial_multipv(self):
        board = chess.Board("4nk1r/1R1bqnp1/p3p1Bp/P1p1P2Q/1BP2P2/7P/6P1/7K w - - 0 1")
        sacrifice = board.parse_san("Bxc5")
        after_sacrifice = board.copy(stack=False)
        after_sacrifice.push(sacrifice)
        queen_capture = after_sacrifice.parse_san("Qxc5")

        def line(move, score_cp, variation=None):
            return {
                "pv": variation or [move],
                "score": chess.engine.PovScore(chess.engine.Cp(score_cp), chess.WHITE),
            }

        multipv = [
            line(board.parse_san("Qd1"), 777),
            line(sacrifice, 746),
            line(board.parse_san("Ba3"), 741),
        ]
        restricted = [line(sacrifice, 780, [sacrifice, queen_capture])]
        engine = SimpleNamespace(analyse=AsyncMock(side_effect=[multipv, restricted]))

        results = await BrilliantDetector(engine, settings()).analyze_position(board)

        self.assertEqual([board.san(result.move) for result in results], ["Bxc5"])
        self.assertEqual(results[0].eval_loss_cp, 0)
        engine.analyse.assert_awaited_with(board, root_moves=[sacrifice])


if __name__ == "__main__":
    unittest.main()
