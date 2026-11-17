from __future__ import annotations

from dataclasses import dataclass

import chess
import chess.engine

from bot.core.config import Settings
from bot.services.engine import EnginePool

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}


@dataclass(frozen=True, slots=True)
class Assessment:
    move: chess.Move
    variation: tuple[chess.Move, ...]
    score_cp: int
    best_score_cp: int
    eval_loss_cp: int
    sacrifice_cp: int
    alternative_margin_cp: int
    confidence_score: int
    qualifies: bool
    alternative_move: chess.Move | None = None
    alternative_score_cp: int | None = None
    alternative_variation: tuple[chess.Move, ...] = ()


def material_balance(board: chess.Board, perspective: chess.Color) -> int:
    balance = 0
    for piece_type, value in PIECE_VALUES.items():
        balance += len(board.pieces(piece_type, perspective)) * value
        balance -= len(board.pieces(piece_type, not perspective)) * value
    return balance


def offered_piece_value(board: chess.Board, move: chess.Move) -> int:
    """Return material offered on the destination if a legal capture exists."""
    if move not in board.legal_moves:
        return 0
    after = board.copy(stack=False)
    mover = board.turn
    after.push(move)
    piece = after.piece_at(move.to_square)
    if piece is None or piece.color != mover or not after.is_attacked_by(not mover, move.to_square):
        return 0
    for reply in after.legal_moves:
        if reply.to_square == move.to_square and after.is_capture(reply):
            return PIECE_VALUES[piece.piece_type]
    return 0


def _score_cp(info: chess.engine.InfoDict, perspective: chess.Color) -> int | None:
    pov = info.get("score")
    return pov.pov(perspective).score(mate_score=100_000) if pov else None


def _forcing_line(board: chess.Board, pv: tuple[chess.Move, ...]) -> bool:
    replay = board.copy(stack=True)
    if not pv or pv[0] not in replay.legal_moves:
        return False
    replay.push(pv[0])
    for move in pv[1:]:
        if move not in replay.legal_moves:
            return False
        if replay.is_capture(move) or move.promotion or replay.gives_check(move):
            return True
        replay.push(move)
    return False


def score_evidence(
    *,
    eval_loss_cp: int,
    score_cp: int,
    sacrifice_cp: int,
    alternative_margin_cp: int,
    forcing: bool,
    legal_move_count: int = 2,
    settings: Settings,
) -> tuple[int, bool]:
    """Score transparent evidence; this is not Chess.com's classification model."""
    if eval_loss_cp > settings.max_eval_loss_cp:
        return 0, False
    if sacrifice_cp < settings.min_sacrifice_cp:
        return 0, False
    if score_cp < settings.min_resulting_eval_cp:
        return 0, False

    quality = 30 if eval_loss_cp <= 10 else 25
    soundness = 25 if score_cp >= 100 else 20 if score_cp >= 0 else 10
    sacrifice = 30 if sacrifice_cp >= 300 else 22
    tactical = 12 if forcing else 0
    difficulty = 10 if alternative_margin_cp >= 60 else 5 if alternative_margin_cp >= 25 else 0
    total = min(100, quality + soundness + sacrifice + tactical + difficulty)
    exceptional = legal_move_count > 1 and (forcing or alternative_margin_cp >= 25)
    return total, total >= settings.brilliant_threshold and exceptional


class BrilliantDetector:
    def __init__(self, engine: EnginePool, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings

    async def analyze_played_move(self, board: chess.Board, move: chess.Move) -> Assessment | None:
        if move not in board.legal_moves:
            raise ValueError("The recorded PGN move is illegal in this position")
        mover = board.turn
        lines = await self.engine.analyse(board, multipv=self.settings.multipv)
        chosen = next((line for line in lines if line.get("pv") and line["pv"][0] == move), None)

        # MultiPV searches can undershoot a promising sacrifice because the
        # engine has to divide its effort across several root moves. Recheck
        # every move that immediately offers material with the move forced.
        # This also handles sacrifices already present in the initial MultiPV.
        if offered_piece_value(board, move) >= self.settings.min_sacrifice_cp:
            restricted = await self.engine.analyse(board, root_moves=[move])
            refined = next((line for line in restricted if line.get("pv") and line["pv"][0] == move), None)
            if refined is not None:
                chosen = refined
        if chosen is None:
            return None
        return self._assess(board, move, chosen, lines, mover)

    async def analyze_position(self, board: chess.Board) -> list[Assessment]:
        lines = await self.engine.analyse(board, multipv=self.settings.multipv)
        assessments = []
        seen: set[chess.Move] = set()
        for line in lines:
            pv = line.get("pv")
            if not pv or pv[0] in seen:
                continue
            seen.add(pv[0])
            move = pv[0]
            chosen = line
            if offered_piece_value(board, move) >= self.settings.min_sacrifice_cp:
                # Re-evaluate sacrifices with a single forced root move. This
                # avoids rejecting a sound move because MultiPV searched it
                # less deeply than the alternatives.
                restricted = await self.engine.analyse(board, root_moves=[move])
                refined = next(
                    (candidate for candidate in restricted if candidate.get("pv") and candidate["pv"][0] == move),
                    None,
                )
                if refined is not None:
                    chosen = refined
            result = self._assess(board, move, chosen, lines, board.turn)
            if result and result.qualifies:
                assessments.append(result)
        return sorted(assessments, key=lambda item: item.confidence_score, reverse=True)

    def _assess(
        self,
        board: chess.Board,
        move: chess.Move,
        chosen: chess.engine.InfoDict,
        root_lines: list[chess.engine.InfoDict],
        mover: chess.Color,
    ) -> Assessment | None:
        pv_raw = chosen.get("pv", [])
        if not pv_raw or pv_raw[0] != move:
            return None
        variation = tuple(pv_raw)
        score_cp = _score_cp(chosen, mover)
        scored_lines = [
            (line, value)
            for line in root_lines
            if (value := _score_cp(line, mover)) is not None
        ]
        root_scores = [value for _, value in scored_lines]
        if score_cp is None or not root_scores:
            return None
        best_score = max(max(root_scores), score_cp)
        loss = max(0, best_score - score_cp)
        other_lines = [
            (line, value)
            for line, value in scored_lines
            if line.get("pv") and line["pv"][0] != move
        ]
        best_alternative = max(other_lines, key=lambda item: item[1], default=None)
        alternative_move = None
        alternative_score = None
        alternative_variation: tuple[chess.Move, ...] = ()
        if best_alternative:
            alternative_line, alternative_score = best_alternative
            alternative_variation = tuple(alternative_line.get("pv", ()))
            if alternative_variation:
                alternative_move = alternative_variation[0]
        margin = score_cp - alternative_score if alternative_score is not None else 0
        # Count only material the played move offers immediately. A later
        # exchange elsewhere in the engine's PV is not evidence that this move
        # was a sacrifice (for example, 1.e4 followed by a pawn trade).
        sacrifice = offered_piece_value(board, move)
        forcing = _forcing_line(board, variation)
        confidence, qualifies = score_evidence(
            eval_loss_cp=loss,
            score_cp=score_cp,
            sacrifice_cp=sacrifice,
            alternative_margin_cp=margin,
            forcing=forcing,
            legal_move_count=board.legal_moves.count(),
            settings=self.settings,
        )
        return Assessment(
            move=move,
            variation=variation,
            score_cp=score_cp,
            best_score_cp=best_score,
            eval_loss_cp=loss,
            sacrifice_cp=sacrifice,
            alternative_margin_cp=margin,
            confidence_score=confidence,
            qualifies=qualifies,
            alternative_move=alternative_move,
            alternative_score_cp=alternative_score,
            alternative_variation=alternative_variation,
        )
