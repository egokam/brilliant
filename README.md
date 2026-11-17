# Brilliant Chess Telegram Bot

A Telegram bot that uses Stockfish to look for unusually strong material sacrifices in PGN games and chess positions. It reports only candidates that pass the configured engine and sacrifice checks. It does not claim to reproduce Chess.com's proprietary Brilliant classification.

## What it supports

- PGN files and PGN text: asks whether to check White or Black, then analyzes only that side's moves that were actually played.
- FEN text: analyzes candidate moves for the side to move. A single position cannot establish which move was played.
- PNG, JPEG, and WebP screenshots: read locally by the bundled Fenshot recognition model, then returned as an SVG board preview with White/Black buttons so you can verify the position and choose whose turn it is.
- Annotated SVG boards, legal SAN variations, duplicate-report suppression, and the `/start`, `/help`, `/analyze`, `/status`, and `/settings` commands.

When no move qualifies, the bot says so. It also reports input errors or a missing engine so you can correct the problem.

## Requirements

- Python 3.11 or newer.
- A Telegram bot token from [@BotFather](https://t.me/BotFather).
- Stockfish installed locally, with its executable available on `PATH` or set through `STOCKFISH_PATH`.
- Node.js 20.9 or newer and npm, for local screenshot recognition.

Stockfish is an external executable; installing the Python requirements does not install it. On Debian or Ubuntu, install the `stockfish` package using the system package manager, then check its location with `command -v stockfish`. Other platforms can use the official Stockfish downloads.

## Local setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm install
cp .env.example .env
```

Edit `.env` and set `BOT_TOKEN`. Set `STOCKFISH_PATH` if the executable is not found automatically. Then start the bot:

```sh
python run.py
```

The bot can start without Stockfish, but chess analysis will be unavailable until the engine is installed and reachable. Screenshot recognition uses the bundled Fenshot model; `npm install` builds its small local adapter automatically. The token is read from `.env` and is not printed in logs. `.env` is excluded from Git.

## Deploy with Docker Compose

On the server, copy the project files and a configured `.env` file, then run:

```sh
docker compose up -d --build
docker compose logs -f brilliant-bot
```

The image installs Python, Node.js, and Stockfish and builds the screenshot recognizer for the server's architecture. The bot restarts after a server reboot, and its SQLite database persists in the `brilliant-bot-data` Docker volume. To deploy an update, copy the changed project files and run `docker compose up -d --build` again. Keep `.env` out of the image and source control.

## Configuration

| Key | Purpose | Default |
| --- | --- | --- |
| `BOT_TOKEN` | Telegram bot token; required to start polling | empty |
| `STOCKFISH_PATH` | Stockfish executable path; empty searches `PATH` | auto-detect |
| `DATABASE_PATH` | SQLite notification database | `./data/bot.db` |
| `ANALYSIS_DEPTH` | Maximum search depth per engine search | `18` |
| `ANALYSIS_TIME` | Time limit in seconds per engine search | `2.0` |
| `MAX_CONCURRENT_ANALYSIS` | Number of Stockfish processes in the pool | `1` |
| `MULTIPV` | Candidate lines examined at each position | `3` |
| `BRILLIANT_THRESHOLD` | Minimum evidence score, from 0 to 100 | `75` |
| `MIN_SACRIFICE_CP` | Minimum temporary material loss in centipawns | `100` |
| `MAX_EVAL_LOSS_CP` | Largest allowed evaluation gap from the best line | `25` |
| `MIN_RESULTING_EVAL_CP` | Rejects candidates below this mover-relative score | `-100` |
| `MAX_PGN_PLIES` | Maximum moves analyzed from one game | `120` |
| `MAX_UPLOAD_MB` | Maximum Telegram image or PGN file size | `10` |
| `MIN_RECOGNITION_CONFIDENCE` | Minimum accepted board-model confidence | `0.70` |
| `BOARD_RECOGNIZER` | `python_module:factory` override for screenshot recognition | bundled local model |
| `LOG_LEVEL` | Python logging level | `INFO` |

Search depth and time are limits, not guarantees of accuracy. The detector requires the played move itself to offer material immediately; later material exchanges elsewhere in a principal variation do not count as sacrifices. This avoids treating routine moves such as `e4` as sacrifices. The result remains a local heuristic, not Chess.com's official label.

## Screenshot recognition

The image service validates PNG, JPEG, and WebP files, checks dimensions, and uses the bundled [Fenshot](https://github.com/scoriiu/fenshot) model to read the board. For camera photos of flat screen boards and diagrams, it also tries OpenCV's checkerboard-corner detector and perspective correction before classification. Conflicting reads with similar confidence are rejected rather than guessed. The image is processed on this machine; it is not sent to an external recognition API. If the first read is uncertain, it retries after suppressing saturated arrow and marker colors. Reads below `MIN_RECOGNITION_CONFIDENCE` are still rejected. After a successful read, the bot sends an SVG preview of the detected position, with White at the bottom, and attaches White/Black buttons so you can verify the pieces and choose the active color.

The model reads the piece placement but a still image does not establish the active color or game history. The selected color supplies the turn; castling rights and en passant are left unset. Perspective correction targets flat boards shown on screens or in diagrams; real 3D pieces, severe glare, and obstructed boards can still need manual correction. To use a different recognition model, set `BOARD_RECOGNIZER` to a `python_module:factory` adapter that accepts a Pillow RGB image and returns a `(fen, confidence)` pair:

```python
# my_chess_model.py
from PIL import Image


class Recognizer:
    def recognize(self, image: Image.Image) -> tuple[str, float]:
        # Run the installed model and return its reconstructed FEN and confidence.
        ...


def create_model() -> Recognizer:
    return Recognizer()
```

Set `BOARD_RECOGNIZER=my_chess_model:create_model` to override the built-in recognizer. The module must be importable in the bot's Python environment. The bot validates the returned FEN and rejects low-confidence results, but it cannot independently verify that every piece was read correctly.

The bundled recognizer adapts Fenshot's MIT-licensed board detector, tile classifier, and model; its license is included at `vision/FENSHOT-LICENSE`. The ONNX Runtime WebAssembly backend runs in single-threaded CPU mode under Node.js.

## Analysis behavior

For PGN moves, the bot compares each played move with Stockfish's MultiPV lines and runs a restricted search for moves that immediately offer material. FEN and screenshot analysis likewise recheck sacrificial moves from the initial MultiPV with a restricted search, so a shallow MultiPV score alone does not discard them. It checks the engine evaluation, whether the move immediately offers material to a legal capture, legal SAN, and tactical continuations. FEN and screenshot analysis report a move as a candidate and never claim that it was played. If no move passes the configured checks, the bot replies that it found no qualifying candidate.

Only engine-backed variations are sent. A candidate must satisfy the configured evaluation and material thresholds as well as the evidence score. This conservative method may miss sacrifices that a deeper search or different recognition model could find. The bot does not use fabricated engine scores or invented chess lines.

## Tests

Run the local test suite with:

```sh
python -m unittest discover -v
```

The Stockfish integration test is skipped when no Stockfish executable is installed. Other tests cover PGN parsing, FEN validation, image validation, the White/Black screenshot buttons, legal variation rendering, scoring filters, and duplicate suppression.

## Project layout

```text
bot/
  core/          configuration and SQLite notification storage
  handlers/      Telegram commands, text, PGN, and image inputs
  services/      engine pool, move detector, PGN, recognition, and reports
vision/          bundled screenshot model and Fenshot image pipeline
tests/           local unit and optional Stockfish integration tests
.env.example     configuration template
package.json     local image-recognition runtime dependencies
run.py           application entry point
```
