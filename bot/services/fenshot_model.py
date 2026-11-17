from __future__ import annotations

import json
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image

from bot.services.board_recognition import RecognitionError


class FenshotBoardModel:
    """Run the local Fenshot ONNX recognizer through its Node.js image pipeline."""

    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        self.script = self.project_root / "recognize_board.mjs"
        self.node = shutil.which("node")
        if not self.node:
            raise RecognitionError("Node.js 20.9 or newer is required for screenshot recognition. Install it, then restart the bot.")
        if not self.script.is_file():
            raise RecognitionError("The local screenshot-recognition script is missing. Reinstall the project files and retry.")

    def recognize(self, image: Image.Image) -> tuple[str, float]:
        stream = BytesIO()
        image.save(stream, format="PNG")
        try:
            result = subprocess.run(
                [self.node, str(self.script)],
                input=stream.getvalue(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.project_root,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RecognitionError("Board recognition took too long. Please send a smaller screenshot and retry.") from exc
        except OSError as exc:
            raise RecognitionError("I couldn't start local board recognition. Run `npm install` and retry.") from exc

        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
            reason = detail[-1] if detail else "Unknown recognition error"
            raise RecognitionError(f"Local board recognition failed: {reason}")
        try:
            recognized = json.loads(result.stdout)
            placement = str(recognized["placement"])
            confidence = float(recognized["confidence"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RecognitionError("The board recognizer returned an unreadable result. Please retry with a clearer image.") from exc

        # The recognizer reads a screenshot's piece placement. The person chooses
        # the active color later, because a still image does not encode the turn.
        return f"{placement} w - - 0 1", confidence


def create_model() -> FenshotBoardModel:
    return FenshotBoardModel()
