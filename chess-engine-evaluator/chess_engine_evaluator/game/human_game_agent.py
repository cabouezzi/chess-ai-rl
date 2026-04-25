from __future__ import annotations

from chess_engine_evaluator.game.game_snapshot import GameSnapshot


class HumanGameAgent:
    def choose_move(self, snapshot: GameSnapshot) -> str:
        del snapshot
        return input("move: ").strip()
