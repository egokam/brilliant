from __future__ import annotations

from dataclasses import dataclass

import chess
import chess.pgn

from bot.core.config import Settings
from bot.services.board_recognition import BoardRecognitionService
from bot.services.brilliant_detector import Assessment, BrilliantDetector
from bot.services.engine import EnginePool
from bot.services.pgn import game_fingerprint


@dataclass(frozen=True, slots=True)
class AnalysisHit:
    report_key: str
    board_before: chess.Board
    assessment: Assessment
    played: bool
    move_number: int


class AnalysisService:
    def __init__(
        self,
        engine: EnginePool,
        settings: Settings,
        recognizer: BoardRecognitionService,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.recognizer = recognizer
        self.detector = BrilliantDetector(engine, settings)

    async def analyze_game(
        self,
        game: chess.pgn.Game,
        *,
        side: chess.Color | None = None,
    ) -> tuple[list[AnalysisHit], bool]:
        board = game.board()
        fingerprint = game_fingerprint(game)
        hits: list[AnalysisHit] = []
        truncated = False
        for index, move in enumerate(game.mainline_moves()):
            if index >= self.settings.max_pgn_plies:
                truncated = True
                break
            if side is not None and board.turn != side:
                board.push(move)
                continue
            before = board.copy(stack=True)
            assessment = await self.detector.analyze_played_move(board, move)
            if assessment and assessment.qualifies:
                hits.append(
                    AnalysisHit(
                        report_key=f"pgn:{fingerprint}:{index}:{move.uci()}",
                        board_before=before,
                        assessment=assessment,
                        played=True,
                        move_number=before.fullmove_number,
                    )
                )
            board.push(move)
        return hits, truncated

    async def analyze_position(self, board: chess.Board) -> list[AnalysisHit]:
        assessments = await self.detector.analyze_position(board)
        position_id = board.fen()
        return [
            AnalysisHit(
                report_key=f"position:{position_id}:{result.move.uci()}",
                board_before=board.copy(stack=True),
                assessment=result,
                played=False,
                move_number=board.fullmove_number,
            )
            for result in assessments
        ]
