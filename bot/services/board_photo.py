from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image


_MAX_DETECT_DIMENSION = 1800
_NORMALIZED_BOARD_SIZE = 1024
_OUTPUT_CORNERS = np.float32(
    [[0, 0], [_NORMALIZED_BOARD_SIZE, 0],
     [_NORMALIZED_BOARD_SIZE, _NORMALIZED_BOARD_SIZE], [0, _NORMALIZED_BOARD_SIZE]]
)


class _GridLine(NamedTuple):
    nx: float
    ny: float
    offset: float
    strength: float


def _group_lines(segments: np.ndarray, family: str, tolerance: float) -> list[_GridLine]:
    measured: list[tuple[float, float, float, float, float]] = []
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length == 0:
            continue
        if dx < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = -dx, -dy
        ux, uy = dx / length, dy / length
        angle = abs(float(np.degrees(np.arctan2(dy, dx))))
        if family == "horizontal" and angle >= 40:
            continue
        if family == "vertical" and angle <= 50:
            continue
        nx, ny = -uy, ux
        offset = nx * float(x1) + ny * float(y1)
        measured.append((offset, nx, ny, length, angle))

    measured.sort(key=lambda item: item[0])
    groups: list[list[tuple[float, float, float, float, float]]] = []
    for item in measured:
        if not groups or item[0] - float(np.average([part[0] for part in groups[-1]])) > tolerance:
            groups.append([])
        groups[-1].append(item)

    lines: list[_GridLine] = []
    for group in groups:
        weights = [part[3] for part in group]
        nx = float(np.average([part[1] for part in group], weights=weights))
        ny = float(np.average([part[2] for part in group], weights=weights))
        norm = float(np.hypot(nx, ny))
        if norm == 0:
            continue
        lines.append(
            _GridLine(
                nx / norm,
                ny / norm,
                float(np.average([part[0] for part in group], weights=weights)),
                float(sum(weights)),
            )
        )
    return lines


def _line_sequences(lines: list[_GridLine], min_dimension: int) -> list[tuple[list[_GridLine], float]]:
    if len(lines) < 7:
        return []
    if len(lines) > 40:
        lines = sorted(sorted(lines, key=lambda line: line.strength, reverse=True)[:40], key=lambda line: line.offset)

    sequences: list[tuple[list[_GridLine], float]] = []
    line_tolerance = max(7.0, min_dimension * 0.01)
    for first in range(len(lines) - 1):
        for last in range(first + 1, len(lines)):
            distance = lines[last].offset - lines[first].offset
            for gap in range(1, 9):
                step = distance / gap
                if step < min_dimension * 0.025 or step > min_dimension * 0.25:
                    continue
                tolerance = max(line_tolerance, step * 0.12)
                for first_index in range(9 - gap):
                    origin = lines[first].offset - first_index * step
                    expected = [origin + index * step for index in range(9)]
                    chosen: list[_GridLine | None] = [None] * 9
                    used: set[int] = set()
                    errors: list[float] = []
                    for index, position in enumerate(expected):
                        nearest = min(
                            (i for i in range(len(lines)) if i not in used),
                            key=lambda i: abs(lines[i].offset - position),
                            default=None,
                        )
                        if nearest is None:
                            continue
                        error = abs(lines[nearest].offset - position)
                        if error <= tolerance:
                            chosen[index] = lines[nearest]
                            used.add(nearest)
                            errors.append(error)
                    if chosen[first_index] is not lines[first] or chosen[first_index + gap] is not lines[last]:
                        continue
                    matches = len(errors)
                    if matches < 7:
                        continue
                    residual = float(np.sqrt(np.mean(np.square(errors))))
                    if residual > max(5.0, step * 0.08):
                        continue
                    expanded = [
                        line if line is not None else _GridLine(
                            min(lines, key=lambda item: abs(item.offset - position)).nx,
                            min(lines, key=lambda item: abs(item.offset - position)).ny,
                            position,
                            0.0,
                        )
                        for position, line in zip(expected, chosen)
                    ]
                    # Prefer a sequence supported by all nine observed lines;
                    # extrapolated boundaries remain a fallback when glare or
                    # pieces hide one or two grid edges.
                    penalized_residual = residual + (9 - matches) * step * 0.15
                    sequences.append((expanded, penalized_residual))

    sequences.sort(
        key=lambda item: sum(line.strength for line in item[0]) / len(item[0]) - item[1] * 20,
        reverse=True,
    )
    unique: list[tuple[list[_GridLine], float]] = []
    for sequence in sequences:
        offsets = np.array([line.offset for line in sequence[0]])
        step = float(np.median(np.diff(offsets)))
        if any(
            np.mean(np.abs(offsets - np.array([line.offset for line in existing[0]]))) < step * 0.15
            for existing in unique
        ):
            continue
        unique.append(sequence)
        if len(unique) == 20:
            break
    return unique


def _intersection(first: _GridLine, second: _GridLine) -> tuple[float, float] | None:
    determinant = first.nx * second.ny - first.ny * second.nx
    if abs(determinant) < 0.2:
        return None
    x = (first.offset * second.ny - first.ny * second.offset) / determinant
    y = (first.nx * second.offset - first.offset * second.nx) / determinant
    return x, y


def _checker_score(warped_gray: np.ndarray) -> float:
    size = warped_gray.shape[0]
    tile = size / 8
    patch_radius = max(1, round(tile / 64))
    values = np.zeros((8, 8), dtype=np.float32)
    for row in range(8):
        for col in range(8):
            samples = []
            for fx, fy in ((0.18, 0.18), (0.82, 0.18), (0.18, 0.82), (0.82, 0.82)):
                x = round((col + fx) * tile)
                y = round((row + fy) * tile)
                patch = warped_gray[
                    max(0, y - patch_radius) : y + patch_radius + 1,
                    max(0, x - patch_radius) : x + patch_radius + 1,
                ]
                samples.append(float(np.median(patch)))
            values[row, col] = float(np.median(samples))
    row_contrast = np.median(np.abs(np.diff(values, axis=1)), axis=1)
    col_contrast = np.median(np.abs(np.diff(values, axis=0)), axis=0)
    # Every row and column should alternate between the two square colors.
    # Requiring the weakest line to retain contrast rejects shifted crops that
    # include a dark UI strip but happen to preserve overall checker parity.
    return min(float(np.min(row_contrast)), float(np.min(col_contrast)))


def _rectify_from_hough(rgb: np.ndarray) -> Image.Image | None:
    height, width = rgb.shape[:2]
    min_dimension = min(width, height)
    if min_dimension < 240:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    min_line = max(70, round(min_dimension * 0.12))
    segments: list[np.ndarray] = []
    for low, high in ((35, 105), (20, 70)):
        edges = cv2.Canny(gray, low, high)
        found = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 360,
            threshold=max(40, round(min_line * 0.24)),
            minLineLength=min_line,
            maxLineGap=max(24, round(min_dimension * 0.025)),
        )
        if found is not None:
            segments.append(found.reshape(-1, 4))
    if not segments:
        return None

    all_segments = np.concatenate(segments)
    group_tolerance = max(4.0, min_dimension * 0.006)
    horizontal = _line_sequences(_group_lines(all_segments, "horizontal", group_tolerance), min_dimension)
    vertical = _line_sequences(_group_lines(all_segments, "vertical", group_tolerance), min_dimension)
    if not horizontal or not vertical:
        return None

    gray_small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    best_score = -1.0
    best_transform = None
    for horizontal_lines, h_residual in horizontal:
        for vertical_lines, v_residual in vertical:
            points = [
                _intersection(horizontal_lines[0], vertical_lines[0]),
                _intersection(horizontal_lines[0], vertical_lines[-1]),
                _intersection(horizontal_lines[-1], vertical_lines[-1]),
                _intersection(horizontal_lines[-1], vertical_lines[0]),
            ]
            if any(point is None for point in points):
                continue
            quad = np.asarray(points, dtype=np.float32)
            area = abs(float(cv2.contourArea(quad)))
            if area < width * height * 0.025 or area > width * height * 0.92:
                continue
            margin_x, margin_y = width * 0.06, height * 0.06
            if (
                np.any(quad[:, 0] < -margin_x)
                or np.any(quad[:, 0] > width + margin_x)
                or np.any(quad[:, 1] < -margin_y)
                or np.any(quad[:, 1] > height + margin_y)
            ):
                continue

            small_quad = quad * np.float32([256 / width, 256 / height])
            small_transform = cv2.getPerspectiveTransform(
                small_quad,
                np.float32([[0, 0], [256, 0], [256, 256], [0, 256]]),
            )
            warped_gray = cv2.warpPerspective(gray_small, small_transform, (256, 256), flags=cv2.INTER_LINEAR)
            score = _checker_score(warped_gray) - 2.0 * (h_residual + v_residual)
            if score > best_score:
                best_score = score
                best_transform = cv2.getPerspectiveTransform(quad, _OUTPUT_CORNERS)

    if best_transform is None or best_score < 12:
        return None
    warped = cv2.warpPerspective(
        rgb,
        best_transform,
        (_NORMALIZED_BOARD_SIZE, _NORMALIZED_BOARD_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped)


def rectify_board_photo(image: Image.Image) -> Image.Image | None:
    """Find a photographed flat chessboard and warp it to a square view.

    This specifically targets camera photos of a screen or diagram. It uses
    the board's 7x7 inner checker intersections to estimate a homography, then
    leaves piece reading to the existing Fenshot classifier. Return None when
    OpenCV cannot establish a complete, trustworthy grid.
    """
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    scale = min(1.0, _MAX_DETECT_DIMENSION / max(width, height))
    if scale < 1.0:
        detect_rgb = cv2.resize(
            rgb,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detect_rgb = rgb

    gray = cv2.cvtColor(detect_rgb, cv2.COLOR_RGB2GRAY)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    flags = (
        cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    corners = None
    for candidate in (gray, equalized):
        found, detected = cv2.findChessboardCornersSB(candidate, (7, 7), flags=flags)
        if found and detected is not None and len(detected) == 49:
            corners = detected.reshape(7, 7, 2).astype(np.float32)
            break
    if corners is None:
        return _rectify_from_hough(rgb)

    if scale < 1.0:
        corners /= scale

    # Map all 49 detected intersections to their ideal coordinates. Fitting
    # every corner is less sensitive to one inaccurate point than extending
    # the four innermost corners to infer the board's outer edges.
    grid = np.arange(1, 8, dtype=np.float32) * (_NORMALIZED_BOARD_SIZE / 8)
    target_x, target_y = np.meshgrid(grid, grid)
    target = np.column_stack((target_x.ravel(), target_y.ravel())).astype(np.float32)
    source = corners.reshape(-1, 2)
    transform, inliers = cv2.findHomography(source, target, method=0)
    if transform is None or inliers is None or np.linalg.cond(transform) > 1e8:
        return _rectify_from_hough(rgb)

    # Reject implausible extrapolations: they usually mean the checkerboard
    # detector locked onto a UI grid instead of the chessboard itself.
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return _rectify_from_hough(rgb)
    board_corners = cv2.perspectiveTransform(_OUTPUT_CORNERS.reshape(1, -1, 2), inverse)[0]
    if not np.isfinite(board_corners).all():
        return _rectify_from_hough(rgb)
    margin_x, margin_y = width * 0.08, height * 0.08
    if (
        np.any(board_corners[:, 0] < -margin_x)
        or np.any(board_corners[:, 0] > width + margin_x)
        or np.any(board_corners[:, 1] < -margin_y)
        or np.any(board_corners[:, 1] > height + margin_y)
    ):
        return _rectify_from_hough(rgb)

    warped = cv2.warpPerspective(
        rgb,
        transform,
        (_NORMALIZED_BOARD_SIZE, _NORMALIZED_BOARD_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped, mode="RGB")
