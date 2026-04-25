from __future__ import annotations

from typing import Protocol

from chess_engine_evaluator.game.game_snapshot import GameSnapshot


class GameAgent(Protocol):
    def choose_move(self, snapshot: GameSnapshot) -> str:
        ...
