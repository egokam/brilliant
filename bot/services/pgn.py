from __future__ import annotations

import hashlib
import io

import chess
import chess.pgn


class PgnInputError(ValueError):
    pass


def parse_pgn_games(text: str, *, max_games: int = 5) -> list[chess.pgn.Game]:
    if not text.strip():
        raise PgnInputError("The PGN is empty")
    if max_games < 1:
        raise ValueError("max_games must be at least 1")
    stream = io.StringIO(text)
    games: list[chess.pgn.Game] = []
    while len(games) < max_games:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        if game.errors:
            details = "; ".join(str(error) for error in game.errors[:2])
            raise PgnInputError(f"The PGN contains an invalid move or notation: {details}")
        root = game.board()
        if not root.is_valid():
            raise PgnInputError("The PGN starts from an invalid chess position")
        if not any(True for _ in game.mainline_moves()):
            raise PgnInputError("The PGN contains no moves to analyze")
        games.append(game)
    if len(games) == max_games and chess.pgn.read_game(stream) is not None:
        raise PgnInputError(f"A single upload can contain at most {max_games} PGN games")
    if not games:
        raise PgnInputError("Could not find a valid PGN game in the input")
    return games


def game_fingerprint(game: chess.pgn.Game) -> str:
    root = game.board()
    moves = " ".join(move.uci() for move in game.mainline_moves())
    identity = "|".join(
        [
            root.fen(),
            game.headers.get("White", ""),
            game.headers.get("Black", ""),
            moves,
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def parse_fen(text: str) -> chess.Board:
    try:
        board = chess.Board(text.strip())
    except ValueError as exc:
        raise PgnInputError(f"That FEN could not be parsed: {exc}") from exc
    if not board.is_valid():
        raise PgnInputError("That FEN describes an invalid chess position.")
    if board.is_game_over(claim_draw=False):
        raise PgnInputError("That position is already finished, so there are no legal moves to analyze.")
    return board
