from __future__ import annotations

import asyncio
import shutil
from collections.abc import Sequence
from pathlib import Path

import chess
import chess.engine


class EngineUnavailable(RuntimeError):
    """Raised when Stockfish cannot be started or has stopped responding."""


class EnginePool:
    """A bounded pool of UCI engine processes, accessed without blocking asyncio."""

    def __init__(
        self,
        executable: str | None,
        depth: int,
        time_limit: float,
        size: int,
    ) -> None:
        self.executable = executable or shutil.which("stockfish")
        self.depth = depth
        self.time_limit = time_limit
        self.size = size
        self._engines: list[chess.engine.SimpleEngine] = []
        self._available: asyncio.Queue[chess.engine.SimpleEngine] = asyncio.Queue()
        self.name = "unavailable"

    @property
    def is_available(self) -> bool:
        return bool(self._engines)

    async def start(self) -> None:
        if not self.executable:
            raise EngineUnavailable(
                "Stockfish was not found. Set STOCKFISH_PATH or install Stockfish on PATH."
            )
        try:
            for _ in range(self.size):
                engine = await asyncio.to_thread(chess.engine.SimpleEngine.popen_uci, self.executable)
                options = engine.options
                config: dict[str, int] = {}
                if "Threads" in options:
                    config["Threads"] = 1
                if "Hash" in options:
                    config["Hash"] = 128
                if config:
                    await asyncio.to_thread(engine.configure, config)
                self._engines.append(engine)
                self._available.put_nowait(engine)
            self.name = str(self._engines[0].id.get("name", "Stockfish"))
        except Exception as exc:
            await self.close()
            raise EngineUnavailable(f"Could not start Stockfish: {exc}") from exc

    async def analyse(
        self,
        board: chess.Board,
        *,
        multipv: int = 1,
        root_moves: Sequence[chess.Move] | None = None,
    ) -> list[chess.engine.InfoDict]:
        if not self._engines:
            raise EngineUnavailable("Stockfish is not available")
        engine = await self._available.get()
        failed = False
        operation: asyncio.Task[object] | None = None
        try:
            kwargs: dict[str, object] = {"multipv": multipv}
            if root_moves is not None:
                kwargs["root_moves"] = list(root_moves)
            operation = asyncio.create_task(
                asyncio.to_thread(
                    engine.analyse,
                    board.copy(stack=True),
                    chess.engine.Limit(depth=self.depth, time=self.time_limit),
                    **kwargs,
                )
            )
            result = await asyncio.shield(operation)
            return result if isinstance(result, list) else [result]
        except asyncio.CancelledError:
            if operation is not None:
                try:
                    await asyncio.shield(operation)
                except BaseException:
                    failed = True
            raise
        except Exception as exc:
            failed = True
            raise EngineUnavailable(f"Stockfish analysis failed: {exc}") from exc
        finally:
            if failed:
                if engine in self._engines:
                    self._engines.remove(engine)
                try:
                    await asyncio.to_thread(engine.quit)
                except Exception:
                    pass
            else:
                self._available.put_nowait(engine)

    async def close(self) -> None:
        engines, self._engines = self._engines, []
        self.name = "unavailable"
        if engines:
            await asyncio.gather(
                *(asyncio.to_thread(engine.quit) for engine in engines),
                return_exceptions=True,
            )
        self._available = asyncio.Queue()
