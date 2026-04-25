from __future__ import annotations

import dataclasses

from chess_engine_evaluator.stockfish_env import GameOutcome, PositionSnapshot


@dataclasses.dataclass(frozen=True)
class GameSnapshot:
    position_history: tuple[PositionSnapshot, ...]
    legal_moves: tuple[str, ...]
    move_history: tuple[str, ...]
    ply_count: int
    outcome: GameOutcome | None
