from __future__ import annotations

from collections.abc import Sequence

import torch

from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.stockfish_env import PositionSnapshot


def fen_to_piece_plane(fen: str, piece_symbol: str) -> list[int]:
    if len(piece_symbol) != 1 or not piece_symbol.isalpha():
        raise ValueError(f"Expected a single piece symbol like 'P' or 'n', got {piece_symbol!r}.")

    fields = fen.split()
    if not fields:
        raise ValueError(f"Expected a full FEN string, got {fen!r}.")

    rows = fields[0].split("/")
    if len(rows) != 8:
        raise ValueError(f"Expected 8 board rows in FEN, got {fields[0]!r}.")

    plane = [0] * 64

    for fen_rank_index, row in enumerate(rows):
        board_rank = 7 - fen_rank_index
        file_index = 0

        for cell in row:
            if cell.isdigit():
                file_index += int(cell)
                continue

            if file_index >= 8:
                raise ValueError(f"Encountered too many files while parsing row {row!r}.")

            if cell == piece_symbol:
                plane[board_rank * 8 + file_index] = 1

            file_index += 1

        if file_index != 8:
            raise ValueError(f"Expected 8 files while parsing row {row!r}, got {file_index}.")

    return plane


def fen_to_piece_planes(fen: str, piece_order: Sequence[str]) -> dict[str, list[int]]:
    fields = fen.split()
    if not fields:
        raise ValueError(f"Expected a full FEN string, got {fen!r}.")

    rows = fields[0].split("/")
    if len(rows) != 8:
        raise ValueError(f"Expected 8 board rows in FEN, got {fields[0]!r}.")

    planes = {piece: [0] * 64 for piece in piece_order}

    for fen_rank_index, row in enumerate(rows):
        board_rank = 7 - fen_rank_index
        file_index = 0

        for cell in row:
            if cell.isdigit():
                file_index += int(cell)
                continue

            if file_index >= 8:
                raise ValueError(f"Encountered too many files while parsing row {row!r}.")

            if cell in planes:
                planes[cell][board_rank * 8 + file_index] = 1

            file_index += 1

        if file_index != 8:
            raise ValueError(f"Expected 8 files while parsing row {row!r}, got {file_index}.")

    return planes


class PositionEncoder:
    def _encode_single_position(self, snapshot: PositionSnapshot) -> list[list[list[float]]]:
        """output shape (18 x 8 x 8)"""
        fields = snapshot.fen.split()
        if len(fields) < 4:
            raise ValueError(f"Expected a full FEN string, got {snapshot.fen!r}.")

        castling_rights = fields[2]
        en_passant_square = fields[3]

        def reshape_plane(flat_plane: list[int]) -> list[list[float]]:
            return [
                [float(value) for value in flat_plane[start : start + 8]]
                for start in range(0, 64, 8)
            ]

        def full_plane(value: float) -> list[list[float]]:
            return [[value] * 8 for _ in range(8)]

        def empty_plane() -> list[list[float]]:
            return full_plane(0.0)

        # Marks the en passant target square (only) from the FEN so the model can see that special capture state.
        def en_passant_plane(square: str) -> list[list[float]]:
            if square == "-":
                return empty_plane()

            files = "abcdefgh"
            file_index = files.index(square[0])
            rank_index = int(square[1]) - 1
            plane = empty_plane()
            plane[rank_index][file_index] = 1.0
            return plane

        piece_order = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
        flat_piece_planes = fen_to_piece_planes(snapshot.fen, piece_order)
        piece_planes = [reshape_plane(flat_piece_planes[piece]) for piece in piece_order]

        return piece_planes + [
            full_plane(1.0 if snapshot.side_to_move == "white" else 0.0),
            full_plane(1.0 if "K" in castling_rights else 0.0),
            full_plane(1.0 if "Q" in castling_rights else 0.0),
            full_plane(1.0 if "k" in castling_rights else 0.0),
            full_plane(1.0 if "q" in castling_rights else 0.0),
            en_passant_plane(en_passant_square),
        ]

    def encode_position_history(self, position_history: Sequence[PositionSnapshot]) -> torch.Tensor:
        if not position_history:
            raise ValueError("Expected at least one snapshot to encode.")

        history_window = list(position_history[-4:])
        while len(history_window) < 4:
            history_window.insert(0, history_window[0])

        planes: list[list[list[float]]] = []
        for position in history_window:
            planes.extend(self._encode_single_position(position))

        ply_count = float(len(position_history))
        planes.append([[ply_count] * 8 for _ in range(8)])
        return torch.tensor(planes, dtype=torch.float32)

    def encode(self, snapshot: GameSnapshot) -> torch.Tensor:
        return self.encode_position_history(snapshot.position_history)
