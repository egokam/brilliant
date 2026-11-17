from __future__ import annotations

import chess
import chess.svg

from bot.services.brilliant_detector import Assessment


def _format_eval(score_cp: int, color: chess.Color) -> str:
    player = "White" if color else "Black"
    if abs(score_cp) >= 99_000:
        side = player if score_cp > 0 else ("Black" if color else "White")
        return f"forced mate indicated for {side}"
    return f"{score_cp / 100:+.2f} pawns for {player}"


def san_variation(board: chess.Board, moves: tuple[chess.Move, ...], limit: int = 16) -> str:
    replay = board.copy(stack=True)
    notation: list[str] = []
    for move in moves[:limit]:
        if move not in replay.legal_moves:
            raise ValueError("The engine returned an illegal principal variation")
        number = replay.fullmove_number
        prefix = f"{number}." if replay.turn == chess.WHITE else f"{number}..."
        notation.append(f"{prefix} {replay.san(move)}")
        replay.push(move)
    if len(moves) > limit:
        notation.append("…")
    return " ".join(notation)


def make_board_preview(board: chess.Board) -> bytes:
    """Render a plain SVG of a position for the user to verify recognition."""
    svg = chess.svg.board(board, size=520, coordinates=True)
    return svg.encode("utf-8")


def make_annotated_board(board: chess.Board, move: chess.Move) -> bytes:
    if move not in board.legal_moves:
        raise ValueError("Cannot annotate an illegal move")
    rendered = board.copy(stack=True)
    rendered.push(move)
    svg = chess.svg.board(
        rendered,
        size=520,
        lastmove=move,
        arrows=[chess.svg.Arrow(move.from_square, move.to_square, color="#157a45")],
        coordinates=True,
    )
    return svg.encode("utf-8")


def build_report(
    board: chess.Board,
    assessment: Assessment,
    *,
    played: bool,
    engine_name: str,
    depth: int,
) -> str:
    mover = board.turn
    move_san = board.san(assessment.move)
    player = "White" if mover else "Black"
    label = "MOVE DETECTED" if played else "MOVE CANDIDATE (not confirmed played)"
    line = san_variation(board, assessment.variation)
    alternative = "No alternative line was returned by MultiPV."
    if assessment.alternative_move is not None:
        alternative_san = board.san(assessment.alternative_move)
        alternative_line = san_variation(board, assessment.alternative_variation)
        alternative_eval = (
            _format_eval(assessment.alternative_score_cp, mover)
            if assessment.alternative_score_cp is not None
            else "unavailable"
        )
        alternative = (
            f"{alternative_san} evaluates at {alternative_eval}.\n"
            f"{alternative_line}"
        )
    response = "No reply was present in the engine line."
    if len(assessment.variation) > 1:
        after_candidate = board.copy(stack=True)
        after_candidate.push(assessment.move)
        response = after_candidate.san(assessment.variation[1])
    return (
        f"BRILLIANT MOVE CANDIDATE — {label}\n"
        f"Move: {move_san}\n"
        f"Player: {player} | Move number: {board.fullmove_number}\n\n"
        "WHY IT QUALIFIES\n"
        f"The move immediately offers about {assessment.sacrifice_cp / 100:.1f} pawns "
        f"to a legal capture. Its engine line is {assessment.eval_loss_cp} centipawns "
        f"from the best line at this search setting; the root evaluation is "
        f"{_format_eval(assessment.score_cp, mover)}.\n\n"
        "STRONGEST RESPONSE\n"
        f"{response}\n\n"
        "ENGINE VARIATION\n"
        f"{line}\n\n"
        "BEST ALTERNATIVE\n"
        f"{alternative}\n\n"
        "ENGINE DETAILS\n"
        f"Best root-line evaluation: {_format_eval(assessment.best_score_cp, mover)}\n"
        f"Candidate root-line evaluation: {_format_eval(assessment.score_cp, mover)}\n"
        f"Evaluation gap from best line: {assessment.eval_loss_cp} cp\n"
        f"Search depth: {depth} | Engine: {engine_name}\n"
        f"Evidence score: {assessment.confidence_score}/100\n\n"
        "This is a local heuristic candidate, not Chess.com's official Game Review label."
    )
