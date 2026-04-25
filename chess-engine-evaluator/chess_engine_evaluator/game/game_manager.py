from __future__ import annotations

from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.stockfish_env import PositionSnapshot, StockfishEnvironment


class GameManager:
    _environment: StockfishEnvironment
    _owns_environment: bool
    _position_history: list[PositionSnapshot]

    def __init__(self, environment: StockfishEnvironment | None = None) -> None:
        self._environment = environment or StockfishEnvironment()
        self._owns_environment = environment is None
        self._position_history: list[PositionSnapshot] = []

    def close(self) -> None:
        if self._owns_environment:
            self._environment.close()

    def __enter__(self) -> GameManager:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self) -> GameSnapshot:
        position = self._environment.reset()
        self._position_history = [position]
        return self.current_turn(position)

    def push(self, move_uci: str) -> GameSnapshot:
        position = self._environment.push(move_uci)
        self._position_history.append(position)
        return self.current_turn(position)

    def current_turn(self, position: PositionSnapshot | None = None) -> GameSnapshot:
        position = position or self._environment.snapshot()
        if not self._position_history:
            self._position_history = [position]
        legal_moves = self._environment.legal_moves()
        if hasattr(self._environment, "outcome_for"):
            outcome = self._environment.outcome_for(legal_moves, position)
        else:
            outcome = self._environment.outcome()
        move_history = self._environment.move_history()

        return GameSnapshot(
            position_history=tuple(self._position_history),
            legal_moves=tuple(legal_moves),
            move_history=tuple(move_history),
            ply_count=len(move_history),
            outcome=outcome,
        )
